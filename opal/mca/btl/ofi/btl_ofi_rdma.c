/* -*- Mode: C; c-basic-offset:4 ; indent-tabs-mode:nil -*- */
/*
 * Copyright (c) 2014-2018 Los Alamos National Security, LLC. All rights
 *                         reserved.
 * Copyright (c) 2018      Intel, Inc, All rights reserved
 * Copyright (c) 2021      Triad National Security, LLC. All rights
 *                         reserved.
 *
 *
 * $COPYRIGHT$
 *
 * Additional copyrights may follow
 *
 * $HEADER$
 */

#include "btl_ofi_rdma.h"

/* A flags argument to fi_writemsg / fi_readmsg replaces the endpoint's
 * default op_flags rather than adding to them (fi_endpoint(3)), so restate
 * the ones the endpoint was opened with (see mca_btl_ofi_component_init). */
#define MCA_BTL_OFI_WRITE_FLAGS (FI_DELIVERY_COMPLETE | FI_COMPLETION)
#define MCA_BTL_OFI_READ_FLAGS  (FI_COMPLETION)

static inline uint64_t mca_btl_ofi_more_flag(int flags)
{
    return (flags & MCA_BTL_DES_FLAGS_RDMA_MORE) ? FI_MORE : 0;
}

/* post a single-segment RMA write (with optional remote CQ data) or read */
static inline ssize_t mca_btl_ofi_rma_msg(mca_btl_ofi_context_t *ofi_context,
                                          mca_btl_ofi_endpoint_t *endpoint, bool write,
                                          void *local_address, size_t size, void *desc,
                                          uint64_t remote_address, uint64_t rkey, uint64_t data,
                                          uint64_t op_flags, void *context)
{
    struct iovec iov = {.iov_base = local_address, .iov_len = size};
    struct fi_rma_iov rma_iov = {.addr = remote_address, .len = size, .key = rkey};
    struct fi_msg_rma msg = {.msg_iov = &iov,
                             .desc = &desc,
                             .iov_count = 1,
                             .addr = endpoint->peer_addr,
                             .rma_iov = &rma_iov,
                             .rma_iov_count = 1,
                             .context = context,
                             .data = data};

    return write ? fi_writemsg(ofi_context->tx_ctx, &msg, op_flags)
                 : fi_readmsg(ofi_context->tx_ctx, &msg, op_flags);
}

/* undo the bookkeeping for an operation the provider did not accept */
static int mca_btl_ofi_post_failed(mca_btl_ofi_module_t *ofi_btl,
                                   mca_btl_ofi_rdma_completion_t *comp, ssize_t rc,
                                   const char *what)
{
    MCA_BTL_OFI_NUM_RDMA_DEC(ofi_btl);
    opal_free_list_return(comp->base.my_list, (opal_free_list_item_t *) comp);

    if (-FI_EAGAIN == rc) {
        return OPAL_ERR_OUT_OF_RESOURCE;
    }

    BTL_ERROR(("%s failed with %zd:%s", what, rc, fi_strerror((int) -rc)));
    MCA_BTL_OFI_ABORT();
    return OPAL_ERROR;
}

OBJ_CLASS_INSTANCE(mca_btl_ofi_rdma_completion_t, opal_free_list_item_t, NULL, NULL);

mca_btl_ofi_rdma_completion_t *
mca_btl_ofi_rdma_completion_alloc(mca_btl_base_module_t *btl, mca_btl_base_endpoint_t *endpoint,
                                  mca_btl_ofi_context_t *ofi_context, void *local_address,
                                  mca_btl_base_registration_handle_t *local_handle,
                                  mca_btl_base_rdma_completion_fn_t cbfunc, void *cbcontext,
                                  void *cbdata, int type)
{
    assert(btl);
    assert(endpoint);
    assert(ofi_context);

    mca_btl_ofi_rdma_completion_t *comp;

    comp = (mca_btl_ofi_rdma_completion_t *) opal_free_list_get(&ofi_context->rdma_comp_list);
    assert(comp);

    comp->base.btl = btl;
    comp->base.endpoint = endpoint;
    comp->base.my_context = ofi_context;
    comp->base.my_list = &ofi_context->rdma_comp_list;
    comp->base.type = type;

    comp->local_address = local_address;
    comp->local_handle = local_handle;
    comp->cbfunc = cbfunc;
    comp->cbcontext = cbcontext;
    comp->cbdata = cbdata;

    comp->comp_ctx.comp = comp;

    return comp;
}

int mca_btl_ofi_get(mca_btl_base_module_t *btl, mca_btl_base_endpoint_t *endpoint,
                    void *local_address, uint64_t remote_address,
                    mca_btl_base_registration_handle_t *local_handle,
                    mca_btl_base_registration_handle_t *remote_handle, size_t size, int flags,
                    int order, mca_btl_base_rdma_completion_fn_t cbfunc, void *cbcontext,
                    void *cbdata)
{

    ssize_t rc;
    mca_btl_ofi_rdma_completion_t *comp;

    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) btl;
    mca_btl_ofi_endpoint_t *btl_endpoint = (mca_btl_ofi_endpoint_t *) endpoint;
    mca_btl_ofi_context_t *ofi_context;

    MCA_BTL_OFI_NUM_RDMA_INC(ofi_btl);

    ofi_context = get_ofi_context(ofi_btl);

    /* create completion context */
    comp = mca_btl_ofi_rdma_completion_alloc(btl, endpoint, ofi_context, local_address,
                                             local_handle, cbfunc, cbcontext, cbdata,
                                             MCA_BTL_OFI_TYPE_GET);

    remote_address = (remote_address - (uint64_t) remote_handle->base_addr);

    /* Remote read data across the wire */
    if (OPAL_LIKELY(!(flags & MCA_BTL_DES_FLAGS_RDMA_MORE))) {
        rc = fi_read(ofi_context->tx_ctx, local_address, size, /* payload */
                     (NULL == local_handle ? NULL : local_handle->desc),
                     btl_endpoint->peer_addr,
                     remote_address,
                     remote_handle->rkey,
                     &comp->comp_ctx); /* completion context */
    } else {
        /* the caller has more to post: let the provider batch them */
        rc = mca_btl_ofi_rma_msg(ofi_context, btl_endpoint, false, local_address, size,
                                 (NULL == local_handle ? NULL : local_handle->desc),
                                 remote_address, remote_handle->rkey, 0,
                                 MCA_BTL_OFI_READ_FLAGS | FI_MORE, &comp->comp_ctx);
    }

    if (OPAL_UNLIKELY(0 != rc)) {
        return mca_btl_ofi_post_failed(ofi_btl, comp, rc, "fi_read");
    }

    return OPAL_SUCCESS;
}

/* ******************* notified RMA ******************* */

/**
 * Notifications travel as remote CQ data: the key the target handed out for a
 * counter rides in the immediate data of an RMA write, the write generates a
 * completion at the target once its data has been placed, and the target's
 * progress turns that completion into an increment of the counter (see
 * mca_btl_ofi_notification_deliver). A notified put is therefore exactly one
 * libfabric operation.
 *
 * libfabric has no remote CQ data for reads, so a notified get is the read
 * followed by a zero-byte write that carries the key. The write must not reach
 * the target before the read has finished with the target's memory. With
 * FI_FENCE the adapter enforces that and both are posted back to back;
 * otherwise the write is posted from the read's completion.
 *
 * MCA_BTL_DES_FLAGS_RDMA_FENCE extends the ordering to every earlier operation
 * to the same peer. FI_FENCE gives exactly that; without it the btl waits for
 * its outstanding operations to complete before posting.
 */

/* apply MCA_BTL_DES_FLAGS_RDMA_FENCE: returns FI_FENCE for the adapter to
 * enforce, or waits for outstanding operations when it cannot */
static inline uint64_t mca_btl_ofi_notify_fence(mca_btl_ofi_module_t *ofi_btl, int flags)
{
    if (!(flags & MCA_BTL_DES_FLAGS_RDMA_FENCE)) {
        return 0;
    }
    if (ofi_btl->use_fence) {
        return FI_FENCE;
    }
    (void) mca_btl_ofi_flush(&ofi_btl->super, NULL);
    return 0;
}

/* a put, notified or not. inlined into both entry points with {notify}
 * constant, so a plain put pays nothing for the notified variant */
static inline int mca_btl_ofi_put_common(mca_btl_base_module_t *btl,
                                         mca_btl_base_endpoint_t *endpoint, void *local_address,
                                         uint64_t remote_address,
                                         mca_btl_base_registration_handle_t *local_handle,
                                         mca_btl_base_registration_handle_t *remote_handle,
                                         size_t size, int flags, bool notify, uint64_t key,
                                         mca_btl_base_rdma_completion_fn_t cbfunc,
                                         void *cbcontext, void *cbdata)
{
    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) btl;
    mca_btl_ofi_endpoint_t *btl_endpoint = (mca_btl_ofi_endpoint_t *) endpoint;
    mca_btl_ofi_rdma_completion_t *comp;
    mca_btl_ofi_context_t *ofi_context;
    /* a zero-byte put_notify may come without a local handle */
    void *desc = (notify && NULL == local_handle) ? NULL : local_handle->desc;
    uint64_t notify_flags = 0;
    ssize_t rc;

    if (notify) {
        notify_flags = FI_REMOTE_CQ_DATA | mca_btl_ofi_notify_fence(ofi_btl, flags);
    }

    MCA_BTL_OFI_NUM_RDMA_INC(ofi_btl);

    ofi_context = get_ofi_context(ofi_btl);

    /* create completion context */
    comp = mca_btl_ofi_rdma_completion_alloc(btl, endpoint, ofi_context, local_address,
                                             local_handle, cbfunc, cbcontext, cbdata,
                                             MCA_BTL_OFI_TYPE_PUT);

    remote_address = (remote_address - (uint64_t) remote_handle->base_addr);

    /* Remote write data across the wire */
    if (OPAL_LIKELY(!notify && !(flags & MCA_BTL_DES_FLAGS_RDMA_MORE))) {
        rc = fi_write(ofi_context->tx_ctx, local_address, size, /* payload */
                      desc, btl_endpoint->peer_addr, remote_address,
                      remote_handle->rkey, &comp->comp_ctx); /* completion context */
    } else {
        /* the key rides as remote CQ data; with RDMA_MORE the caller has more
         * to post and the provider may batch them */
        rc = mca_btl_ofi_rma_msg(ofi_context, btl_endpoint, true, local_address, size, desc,
                                 remote_address, remote_handle->rkey, key,
                                 MCA_BTL_OFI_WRITE_FLAGS | mca_btl_ofi_more_flag(flags) | notify_flags,
                                 &comp->comp_ctx);
    }

    if (OPAL_UNLIKELY(0 != rc)) {
        return mca_btl_ofi_post_failed(ofi_btl, comp, rc, "fi_write");
    }

    return OPAL_SUCCESS;
}

int mca_btl_ofi_put(mca_btl_base_module_t *btl, mca_btl_base_endpoint_t *endpoint,
                    void *local_address, uint64_t remote_address,
                    mca_btl_base_registration_handle_t *local_handle,
                    mca_btl_base_registration_handle_t *remote_handle, size_t size, int flags,
                    int order, mca_btl_base_rdma_completion_fn_t cbfunc, void *cbcontext,
                    void *cbdata)
{
    return mca_btl_ofi_put_common(btl, endpoint, local_address, remote_address, local_handle,
                                  remote_handle, size, flags, false, 0, cbfunc, cbcontext, cbdata);
}

int mca_btl_ofi_put_notify(mca_btl_base_module_t *btl, mca_btl_base_endpoint_t *endpoint,
                           void *local_address, uint64_t remote_address,
                           mca_btl_base_registration_handle_t *local_handle,
                           mca_btl_base_registration_handle_t *remote_handle, size_t size,
                           int flags, int order, uint64_t key,
                           mca_btl_base_rdma_completion_fn_t cbfunc, void *cbcontext,
                           void *cbdata)
{
    return mca_btl_ofi_put_common(btl, endpoint, local_address, remote_address, local_handle,
                                  remote_handle, size, flags, true, key, cbfunc, cbcontext,
                                  cbdata);
}

int mca_btl_ofi_post_notify_write(mca_btl_ofi_context_t *context,
                                  mca_btl_ofi_rdma_completion_t *comp)
{
    mca_btl_ofi_endpoint_t *btl_endpoint = (mca_btl_ofi_endpoint_t *) comp->base.endpoint;
    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) comp->base.btl;

    /* zero bytes: the write only exists to carry the key. with FI_FENCE the
     * adapter holds it until the read (and everything before it) completes */
    return (int) mca_btl_ofi_rma_msg(context, btl_endpoint, true, NULL, 0, NULL,
                                     comp->remote_address, comp->rkey, comp->notify_key,
                                     MCA_BTL_OFI_WRITE_FLAGS | FI_REMOTE_CQ_DATA
                                         | ofi_btl->notify_write_flags,
                                     &comp->notify_ctx);
}

int mca_btl_ofi_get_notify(mca_btl_base_module_t *btl, mca_btl_base_endpoint_t *endpoint,
                           void *local_address, uint64_t remote_address,
                           mca_btl_base_registration_handle_t *local_handle,
                           mca_btl_base_registration_handle_t *remote_handle, size_t size,
                           int flags, int order, uint64_t key,
                           mca_btl_base_rdma_completion_fn_t cbfunc, void *cbcontext,
                           void *cbdata)
{
    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) btl;
    mca_btl_ofi_endpoint_t *btl_endpoint = (mca_btl_ofi_endpoint_t *) endpoint;
    mca_btl_ofi_rdma_completion_t *comp;
    mca_btl_ofi_context_t *ofi_context;
    ssize_t rc;

    /* the write's fence comes from notify_write_flags */
    (void) mca_btl_ofi_notify_fence(ofi_btl, flags);

    MCA_BTL_OFI_NUM_RDMA_INC(ofi_btl);

    ofi_context = get_ofi_context(ofi_btl);

    comp = mca_btl_ofi_rdma_completion_alloc(btl, endpoint, ofi_context, local_address,
                                             local_handle, cbfunc, cbcontext, cbdata,
                                             MCA_BTL_OFI_TYPE_GET_NOTIFY);

    comp->notify_ctx.comp = comp;
    comp->remote_address = (remote_address - (uint64_t) remote_handle->base_addr);
    comp->rkey = remote_handle->rkey;
    comp->notify_key = key;
    comp->status = OPAL_SUCCESS;
    /* with FI_FENCE the write is posted right away and both it and the read
     * complete through this object; without it the read's completion posts
     * the write (see complete_op_context) */
    comp->pending_ops = ofi_btl->use_fence ? 2 : 1;

    /* with FI_FENCE the write follows immediately, so the read always has more behind it */
    rc = mca_btl_ofi_rma_msg(ofi_context, btl_endpoint, false, local_address, size,
                             (NULL == local_handle ? NULL : local_handle->desc),
                             comp->remote_address, comp->rkey, 0,
                             MCA_BTL_OFI_READ_FLAGS
                                 | (ofi_btl->use_fence ? FI_MORE : mca_btl_ofi_more_flag(flags)),
                             &comp->comp_ctx);
    if (OPAL_UNLIKELY(0 != rc)) {
        return mca_btl_ofi_post_failed(ofi_btl, comp, rc, "fi_read");
    }

    if (ofi_btl->use_fence) {
        /* the read is posted and owns the completion now, so a write that the
         * provider cannot take yet is queued for progress to retry rather than
         * reported to the caller. FI_FENCE still applies when it is posted. */
        if (OPAL_UNLIKELY(0 != mca_btl_ofi_post_or_queue_notify_write(ofi_context, comp))) {
            MCA_BTL_OFI_ABORT();
        }
    }

    return OPAL_SUCCESS;
}

int mca_btl_ofi_flush(mca_btl_base_module_t *btl, mca_btl_base_endpoint_t *endpoint)
{
    mca_btl_ofi_module_t *ofi_btl = (mca_btl_ofi_module_t *) btl;

    while (ofi_btl->outstanding_rdma > 0) {
        (void) mca_btl_ofi_component.super.btl_progress();
    }

    return OPAL_SUCCESS;
}
