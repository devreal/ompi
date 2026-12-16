/* -*- Mode: C; c-basic-offset:4 ; indent-tabs-mode:nil -*- */
/*
 * Copyright (c) 2026      The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 */

#include "opal_config.h"

#include "btl_ofi.h"
#include "opal/mca/timer/base/base.h"
#include "opal/sys/atomic.h"

/**
 * Notification counters.
 *
 * A notification is a counter in this process's memory that this process
 * advances when a notified operation from a peer lands here. The peer names
 * the counter by a key, which it sends as the remote CQ data of an RMA write
 * (see mca_btl_ofi_put_notify / mca_btl_ofi_get_notify). The write produces a
 * completion in this process's CQ once its data has been placed, and progress
 * hands the key to mca_btl_ofi_notification_deliver, which increments the
 * counter.
 *
 * Only this process's CPU ever increments a counter, so it is a plain atomic
 * rather than a libfabric counter (fi_cntr): creating one cannot fail for
 * lack of provider resources, and reading or advancing it never calls into
 * the provider. Because the key travels with the data, counters need no
 * memory registration of their own either: every counter works with the
 * ordinary registration of any region.
 *
 * A key is a slot in the module's notification table plus that slot's
 * generation. Remote CQ data is at least 4 bytes (fi_domain(3)), which fits
 * both. The generation lets a notification that arrives after its counter was
 * destroyed be dropped instead of credited to a later counter in the same slot.
 */

#define MCA_BTL_OFI_NOTIFY_SLOT_BITS 16
#define MCA_BTL_OFI_NOTIFY_SLOT_MASK ((1u << MCA_BTL_OFI_NOTIFY_SLOT_BITS) - 1)

struct mca_btl_base_notification_t {
    /* notifications delivered so far. progress threads working on different
     * contexts may deliver to the same counter concurrently */
    opal_atomic_int64_t value;
    uint64_t key;
};

static inline uint64_t mca_btl_ofi_notification_key(int slot, uint16_t generation)
{
    return ((uint64_t) generation << MCA_BTL_OFI_NOTIFY_SLOT_BITS) | (uint64_t) slot;
}

/* a table slot is only written with every context lock held. progress reads
 * the table with its own context lock held, so it never sees a notification
 * that is being torn down. */
static void mca_btl_ofi_notification_lock_all(mca_btl_ofi_module_t *module)
{
    for (int i = 0; i < module->num_contexts; ++i) {
        mca_btl_ofi_context_lock(&module->contexts[i]);
    }
}

static void mca_btl_ofi_notification_unlock_all(mca_btl_ofi_module_t *module)
{
    for (int i = 0; i < module->num_contexts; ++i) {
        mca_btl_ofi_context_unlock(&module->contexts[i]);
    }
}

int mca_btl_ofi_notification_create(mca_btl_base_module_t *btl,
                                    struct mca_btl_base_notification_t **notification,
                                    uint64_t *key)
{
    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) btl;
    struct mca_btl_base_notification_t *notify;
    int slot = -1;

    /* calloc starts the counter at zero */
    notify = calloc(1, sizeof(*notify));
    if (OPAL_UNLIKELY(NULL == notify)) {
        return OPAL_ERR_OUT_OF_RESOURCE;
    }

    OPAL_THREAD_LOCK(&ofi_btl->module_lock);

    if (NULL == ofi_btl->notify_table) {
        ofi_btl->notify_table = calloc(mca_btl_ofi_component.notify_max,
                                       sizeof(ofi_btl->notify_table[0]));
        if (NULL != ofi_btl->notify_table) {
            ofi_btl->notify_table_size = mca_btl_ofi_component.notify_max;
        }
    }

    for (int i = 0; i < ofi_btl->notify_table_size; ++i) {
        if (NULL == ofi_btl->notify_table[i].notify) {
            slot = i;
            break;
        }
    }

    if (OPAL_UNLIKELY(slot < 0)) {
        OPAL_THREAD_UNLOCK(&ofi_btl->module_lock);
        BTL_VERBOSE(("%s: all %d notification counters are in use", ofi_btl->linux_device_name,
                     ofi_btl->notify_table_size));
        free(notify);
        return OPAL_ERR_OUT_OF_RESOURCE;
    }

    notify->key = mca_btl_ofi_notification_key(slot, ++ofi_btl->notify_table[slot].generation);

    mca_btl_ofi_notification_lock_all(ofi_btl);
    ofi_btl->notify_table[slot].notify = notify;
    mca_btl_ofi_notification_unlock_all(ofi_btl);

    OPAL_THREAD_UNLOCK(&ofi_btl->module_lock);

    *notification = notify;
    *key = notify->key;

    return OPAL_SUCCESS;
}

int mca_btl_ofi_notification_destroy(mca_btl_base_module_t *btl,
                                     struct mca_btl_base_notification_t *notification)
{
    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) btl;

    if (OPAL_UNLIKELY(NULL == notification)) {
        return OPAL_SUCCESS;
    }

    OPAL_THREAD_LOCK(&ofi_btl->module_lock);
    mca_btl_ofi_notification_lock_all(ofi_btl);
    ofi_btl->notify_table[notification->key & MCA_BTL_OFI_NOTIFY_SLOT_MASK].notify = NULL;
    mca_btl_ofi_notification_unlock_all(ofi_btl);
    OPAL_THREAD_UNLOCK(&ofi_btl->module_lock);

    free(notification);

    return OPAL_SUCCESS;
}

void mca_btl_ofi_notification_deliver(mca_btl_ofi_module_t *module, uint64_t key)
{
    uint64_t slot = key & MCA_BTL_OFI_NOTIFY_SLOT_MASK;
    struct mca_btl_base_notification_t *notify;

    if (OPAL_UNLIKELY(slot >= (uint64_t) module->notify_table_size)) {
        return;
    }

    notify = module->notify_table[slot].notify;
    /* a stale key: the counter it named has been destroyed */
    if (OPAL_UNLIKELY(NULL == notify || notify->key != key)) {
        return;
    }

    /* a reader that sees the new value goes on to read the data this
     * completion announced. order the increment after the completion was
     * read, as the acquire/release add of an fi_cntr did; OPAL's atomic
     * add may be relaxed */
    opal_atomic_wmb();
    (void) opal_atomic_add_fetch_64(&notify->value, 1);
}

void mca_btl_ofi_notification_finalize(mca_btl_ofi_module_t *module)
{
    for (int i = 0; i < module->notify_table_size; ++i) {
        free(module->notify_table[i].notify);
    }

    free(module->notify_table);
    module->notify_table = NULL;
    module->notify_table_size = 0;
}

int mca_btl_ofi_notification_read(mca_btl_base_module_t *btl,
                                  struct mca_btl_base_notification_t *notification,
                                  uint64_t *value)
{
    (void) btl;

    *value = (uint64_t) notification->value;

    return OPAL_SUCCESS;
}

int mca_btl_ofi_notification_wait(mca_btl_base_module_t *btl,
                                  struct mca_btl_base_notification_t *notification,
                                  uint64_t threshold, int timeout)
{
    opal_timer_t deadline = 0;

    (void) btl;

    /* the counter only moves when progress processes the completions that
     * carry notifications, so drive progress while polling it */
    if (timeout > 0) {
        deadline = opal_timer_base_get_usec() + (opal_timer_t) timeout * 1000;
    }

    while (1) {
        if ((uint64_t) notification->value >= threshold) {
            opal_atomic_rmb();
            return OPAL_SUCCESS;
        }

        if (0 == timeout || (timeout > 0 && opal_timer_base_get_usec() >= deadline)) {
            return OPAL_ERR_TIMEOUT;
        }

        (void) mca_btl_ofi_component.super.btl_progress();
    }
}
