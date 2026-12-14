#define _DEFAULT_SOURCE
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

typedef struct { char dev_name[64]; uint8_t gid[16]; uint16_t lid; uint8_t port_num, active_mtu, link_layer, gid_index, max_rd_atomic, _pad; } ckpt_rdma_info_t;

static uint64_t mmap_impl(int fd, size_t len, int prot, int flags) {
    void *p = (fd < 0 || !len) ? MAP_FAILED : mmap(NULL, len, prot, flags, fd, 0);
    return (p == MAP_FAILED) ? 0 : (uint64_t)(uintptr_t)p;
}
uint64_t ckpt_rdma_mmap_ro(int fd, size_t len) { return mmap_impl(fd, len, PROT_READ, MAP_SHARED); }
uint64_t ckpt_rdma_mmap_priv_rw(int fd, size_t len) { return mmap_impl(fd, len, PROT_READ | PROT_WRITE, MAP_PRIVATE); }
void ckpt_rdma_munmap(uint64_t addr, size_t len) { if (addr && len) (void)munmap((void *)(uintptr_t)addr, len); }

#if (defined(CKPT_CACHE_USE_IBVERBS) || defined(HAVE_IBVERBS)) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#define CKPT_RDMA_ENABLED 1
#endif
#endif
#ifndef CKPT_RDMA_ENABLED
#define CKPT_RDMA_ENABLED 0
#endif

#if CKPT_RDMA_ENABLED
#include <infiniband/verbs.h>
typedef struct { struct ibv_context *ib; struct ibv_pd *pd; ckpt_rdma_info_t info; } ckpt_rdma_ctx_t;
typedef struct { ckpt_rdma_ctx_t *ctx; struct ibv_cq *cq; struct ibv_qp *qp; uint32_t psn; } ckpt_rdma_qp_t;

static int pick_gid(struct ibv_context *ib, uint8_t port, uint8_t *out_idx, union ibv_gid *out_gid) {
    struct ibv_gid_entry entries[32];
    ssize_t n = ibv_query_gid_table(ib, entries, 32, 0);
    int best_rank = -1, best_idx = -1;
    for (ssize_t i = 0; i < n; i++) {
        const struct ibv_gid_entry *e = &entries[i];
        if ((int)e->port_num != port || !e->gid.global.interface_id) continue;
        if (e->gid_type == IBV_GID_TYPE_ROCE_V2 && (e->gid.global.subnet_prefix & 0xffffULL) == 0x80feULL) continue;
        int v4 = (!e->gid.global.subnet_prefix && e->gid.raw[10] == 0xff && e->gid.raw[11] == 0xff && e->gid.raw[12] != 127);
        int r = (e->gid_type == IBV_GID_TYPE_ROCE_V2) ? (v4 ? 4 : 3) : (e->gid_type == IBV_GID_TYPE_IB ? (v4 ? 2 : 1) : 0);
        if (r > best_rank) { best_rank = r; best_idx = (int)e->gid_index; *out_gid = e->gid; }
    }
    if (best_idx >= 0) { *out_idx = (uint8_t)best_idx; return 0; }
    static const uint8_t fb[2] = {3, 0};
    for (size_t k = 0; k < 2; k++) {
        union ibv_gid g;
        if (!ibv_query_gid(ib, port, fb[k], &g) && (g.global.subnet_prefix || g.global.interface_id)) { *out_idx = fb[k]; *out_gid = g; return 0; }
    }
    return -1;
}
static int cmp_str(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

static int scan_devs(const char *dev_name, char *out, size_t cap, ckpt_rdma_info_t *out_info, void **out_ctx) {
    if (out && cap > 0) out[0] = '\0';
    int nr = 0, nb = 0, no = 0, has_dev = (dev_name && dev_name[0]);
    struct ibv_device **devs = ibv_get_device_list(&nr);
    if (!devs || nr <= 0) { if (devs) ibv_free_device_list(devs); return 0; }
    const char *bond[64], *other[64];
    for (int pass = 0; pass < (out_ctx ? 2 : 1); pass++) {
        for (int i = 0; i < nr; i++) {
            const char *name = ibv_get_device_name(devs[i]);
            if (!name || !name[0] || (has_dev && strcmp(name, dev_name))) continue;
            if (!has_dev && out_ctx && pass == 0 && strncmp(name, "mlx5_bond", 9)) continue;
            struct ibv_context *ib = ibv_open_device(devs[i]);
            struct ibv_device_attr da; struct ibv_port_attr pa; union ibv_gid gid; uint8_t gi = 0; int port = -1;
            if (ib && !ibv_query_device(ib, &da))
                for (int p = 1; p <= (int)da.phys_port_cnt && port < 0; p++)
                    if (!ibv_query_port(ib, (uint8_t)p, &pa) && pa.state == IBV_PORT_ACTIVE && !pick_gid(ib, (uint8_t)p, &gi, &gid)) port = p;
            struct ibv_pd *pd = NULL; ckpt_rdma_ctx_t *res = NULL;
            if (out_ctx && port > 0 && (pd = ibv_alloc_pd(ib)) && (res = (ckpt_rdma_ctx_t *)calloc(1, sizeof(*res)))) {
                int mra = da.max_qp_rd_atom < da.max_qp_init_rd_atom ? da.max_qp_rd_atom : da.max_qp_init_rd_atom;
                res->ib = ib; res->pd = pd;
                snprintf(res->info.dev_name, sizeof(res->info.dev_name), "%s", name);
                memcpy(res->info.gid, gid.raw, 16);
                res->info.lid = pa.lid; res->info.port_num = (uint8_t)port; res->info.active_mtu = (uint8_t)pa.active_mtu;
                res->info.link_layer = pa.link_layer; res->info.gid_index = gi;
                res->info.max_rd_atomic = (uint8_t)(mra > 16 ? 16 : (mra < 1 ? 1 : mra));
                *out_info = res->info; *out_ctx = res;
                ibv_free_device_list(devs);
                return 1;
            }
            if (pd) ibv_dealloc_pd(pd);
            if (ib) ibv_close_device(ib);
            if (!out_ctx && port > 0) { if (!strncmp(name, "mlx5_bond", 9)) { if (nb < 64) bond[nb++] = name; } else if (no < 64) other[no++] = name; }
        }
        if (has_dev) break;
    }
    const char **sel = nb ? bond : other; int cnt = nb ? nb : no;
    if (!out_ctx && cnt > 1) qsort((void *)sel, (size_t)cnt, sizeof(sel[0]), cmp_str);
    for (size_t i = 0, pos = 0; !out_ctx && out && cap > 0 && (int)i < cnt && pos + 1 < cap; i++) {
        int w = snprintf(out + pos, cap - pos, "%s%s", i ? "," : "", sel[i]);
        if (w < 0 || (size_t)w >= cap - pos) break;
        pos += (size_t)w;
    }
    ibv_free_device_list(devs);
    return out_ctx ? 0 : cnt;
}
int ckpt_rdma_list_devs(char *out, size_t cap) { return scan_devs(NULL, out, cap, NULL, NULL); }
void *ckpt_rdma_open(const char *d, ckpt_rdma_info_t *o) { void *c = NULL; if (o) (void)scan_devs(d, NULL, 0, o, &c); return c; }

void ckpt_rdma_close(void *p) { ckpt_rdma_ctx_t *c = (ckpt_rdma_ctx_t *)p; if (!c) return; if (c->pd) ibv_dealloc_pd(c->pd); if (c->ib) ibv_close_device(c->ib); free(c); }
void ckpt_rdma_dereg_mr(void *m) { if (m) (void)ibv_dereg_mr((struct ibv_mr *)m); }

void *ckpt_rdma_reg_mr(void *p, uint64_t addr, size_t len, int flags, uint32_t *lk, uint32_t *rk, int *err) {
    ckpt_rdma_ctx_t *c = (ckpt_rdma_ctx_t *)p;
    if (!c || !addr || !len) { if (err) *err = EINVAL; return NULL; }
    errno = 0;
    struct ibv_mr *mr = ibv_reg_mr(c->pd, (void *)(uintptr_t)addr, len, ((flags & 1) ? IBV_ACCESS_LOCAL_WRITE : 0) | ((flags & 2) ? IBV_ACCESS_REMOTE_READ : 0));
    if (!mr) { if (err) *err = errno ? errno : EIO; return NULL; }
    if (err) *err = 0;
    if (lk) *lk = mr->lkey;
    if (rk) *rk = mr->rkey;
    return mr;
}

void *ckpt_rdma_qp_create(void *p, uint32_t *out_qpn, uint32_t *out_psn) {
    ckpt_rdma_ctx_t *c = (ckpt_rdma_ctx_t *)p;
    if (!c || !out_qpn || !out_psn) return NULL;
    struct ibv_cq *cq = ibv_create_cq(c->ib, 64, NULL, NULL, 0);
    struct ibv_qp_init_attr ia = {.send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC, .cap = {.max_send_wr = 32, .max_recv_wr = 4, .max_send_sge = 1, .max_recv_sge = 1}};
    struct ibv_qp *iqp = cq ? ibv_create_qp(c->pd, &ia) : NULL;
    struct ibv_qp_attr attr = {.qp_state = IBV_QPS_INIT, .pkey_index = 0, .port_num = c->info.port_num, .qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ};
    ckpt_rdma_qp_t *qp = (iqp && !ibv_modify_qp(iqp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS)) ? (ckpt_rdma_qp_t *)calloc(1, sizeof(*qp)) : NULL;
    if (!qp) { if (iqp) ibv_destroy_qp(iqp); if (cq) ibv_destroy_cq(cq); return NULL; }
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    qp->ctx = c; qp->cq = cq; qp->qp = iqp; qp->psn = ((uint32_t)ts.tv_nsec ^ (uint32_t)(uintptr_t)qp) & 0x00ffffffU;
    *out_qpn = iqp->qp_num; *out_psn = qp->psn;
    return qp;
}

int ckpt_rdma_qp_connect(void *p, uint32_t r_qpn, uint32_t r_psn, uint16_t r_lid, const uint8_t *r_gid, uint8_t r_mtu) {
    ckpt_rdma_qp_t *qp = (ckpt_rdma_qp_t *)p;
    if (!qp || !r_gid) return -EINVAL;
    uint8_t lmtu = qp->ctx->info.active_mtu;
    struct ibv_qp_attr rtr = {.qp_state = IBV_QPS_RTR, .path_mtu = (enum ibv_mtu)((r_mtu > 0 && r_mtu < lmtu) ? r_mtu : lmtu), .dest_qp_num = r_qpn, .rq_psn = r_psn & 0x00ffffffU, .max_dest_rd_atomic = qp->ctx->info.max_rd_atomic, .min_rnr_timer = 12, .ah_attr = {.dlid = r_lid, .port_num = qp->ctx->info.port_num}};
    if (qp->ctx->info.link_layer == IBV_LINK_LAYER_ETHERNET || !r_lid) { rtr.ah_attr.is_global = 1; rtr.ah_attr.grh.sgid_index = qp->ctx->info.gid_index; rtr.ah_attr.grh.hop_limit = 64; memcpy(rtr.ah_attr.grh.dgid.raw, r_gid, 16); }
    if (ibv_modify_qp(qp->qp, &rtr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER)) return errno ? -errno : -EIO;
    struct ibv_qp_attr rts = {.qp_state = IBV_QPS_RTS, .timeout = 18, .retry_cnt = 7, .rnr_retry = 7, .sq_psn = qp->psn, .max_rd_atomic = qp->ctx->info.max_rd_atomic};
    return ibv_modify_qp(qp->qp, &rts, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) ? (errno ? -errno : -EIO) : 0;
}

static uint64_t monotonic_ns(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec; }

int ckpt_rdma_read_multi(void **qps, const uint64_t *la, const uint32_t *lk, const uint64_t *ra, const uint32_t *rk, const uint32_t *lens, int n_ops, int timeout_ms) {
    if (!n_ops) return 0;
    if (n_ops < 0 || n_ops > 64 || !qps || !la || !lk || !ra || !rk || !lens) return -EINVAL;
    for (int i = 0; i < n_ops; i++) if (lens[i] && !qps[i]) return -EINVAL;
    uint8_t done[64] = {0}; int rem = 0;
    for (int i = 0; i < n_ops; i++) {
        if (!lens[i]) { done[i] = 1; continue; }
        struct ibv_sge sge = {.addr = la[i], .length = lens[i], .lkey = lk[i]};
        struct ibv_send_wr wr = {.wr_id = (uint64_t)i + 1, .sg_list = &sge, .num_sge = 1, .opcode = IBV_WR_RDMA_READ, .send_flags = IBV_SEND_SIGNALED, .wr = {.rdma = {.remote_addr = ra[i], .rkey = rk[i]}}};
        struct ibv_send_wr *bad = NULL;
        if (ibv_post_send(((ckpt_rdma_qp_t *)qps[i])->qp, &wr, &bad)) return -EIO;
        rem++;
    }
    uint64_t deadline = monotonic_ns() + (uint64_t)(timeout_ms > 0 ? timeout_ms : 15000) * 1000000ULL;
    for (int iter = 0; rem > 0; iter++) {
        int got = 0;
        for (int i = 0; i < n_ops && rem > 0; i++) {
            if (done[i]) continue;
            struct ibv_wc wc; int n = ibv_poll_cq(((ckpt_rdma_qp_t *)qps[i])->cq, 1, &wc);
            if (n > 0) { if (wc.status != IBV_WC_SUCCESS) return -1000 - (int)wc.status; done[(wc.wr_id >= 1 && wc.wr_id <= (uint64_t)n_ops && !done[wc.wr_id - 1]) ? (int)(wc.wr_id - 1) : i] = 1; rem--; got = 1; }
            else if (n < 0) return -EIO;
        }
        if (rem > 0) { if (monotonic_ns() >= deadline) return -ETIMEDOUT; if (!got && iter >= 2000) usleep(20); }
    }
    return 0;
}
void ckpt_rdma_qp_destroy(void *p) { ckpt_rdma_qp_t *qp = (ckpt_rdma_qp_t *)p; if (!qp) return; if (qp->qp) (void)ibv_destroy_qp(qp->qp); if (qp->cq) (void)ibv_destroy_cq(qp->cq); free(qp); }
#else
int ckpt_rdma_list_devs(char *out, size_t cap) { if (out && cap > 0) out[0] = '\0'; return 0; }
void *ckpt_rdma_open(const char *d, ckpt_rdma_info_t *o) { (void)d; (void)o; return NULL; }
void ckpt_rdma_close(void *p) { (void)p; }
void *ckpt_rdma_reg_mr(void *p, uint64_t a, size_t l, int f, uint32_t *lk, uint32_t *rk, int *e) { (void)p; (void)a; (void)l; (void)f; (void)lk; (void)rk; if (e) *e = ENOSYS; return NULL; }
void ckpt_rdma_dereg_mr(void *p) { (void)p; }
void *ckpt_rdma_qp_create(void *p, uint32_t *q, uint32_t *s) { (void)p; (void)q; (void)s; return NULL; }
int ckpt_rdma_qp_connect(void *p, uint32_t q, uint32_t s, uint16_t l, const uint8_t *g, uint8_t m) { (void)p; (void)q; (void)s; (void)l; (void)g; (void)m; return -ENOSYS; }
int ckpt_rdma_read_multi(void **qps, const uint64_t *la, const uint32_t *lk, const uint64_t *ra, const uint32_t *rk, const uint32_t *lens, int n, int t) { (void)qps; (void)la; (void)lk; (void)ra; (void)rk; (void)lens; (void)t; return n == 0 ? 0 : -ENOSYS; }
void ckpt_rdma_qp_destroy(void *p) { (void)p; }
#endif
int ckpt_rdma_read(void *p, uint64_t laddr, uint32_t lkey, uint64_t raddr, uint32_t rkey, uint32_t length, int timeout_ms) { return ckpt_rdma_read_multi(&p, &laddr, &lkey, &raddr, &rkey, &length, 1, timeout_ms); }
