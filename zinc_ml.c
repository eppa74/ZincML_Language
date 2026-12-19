#define _GNU_SOURCE 1
#define _DEFAULT_SOURCE 1
/* ============================================================
 * zinc_ml.c  —  C11 移植版
 * 由 zinc_ml.cpp（模块版, 3645 行）逐能力移植
 *
 * 关键替换：
 *   shared_ptr<Tensor>/<Value>  ->  手写引用计数 (rc / ref / unref)
 *   std::function 反向闭包       ->  op 码 + 节点内捕获字段 + t_bw() 分派
 *   异常 try/catch               ->  setjmp/longjmp 守卫栈
 *   unordered_map                ->  FNV-1a 开链哈希表
 *   vector / string              ->  Vec / SB
 *   dynamic_pointer_cast (RTTI)  ->  标签联合体 NT / VT
 *   std::thread parallel_for     ->  pthread（只用在 matmul 热路径）
 *   std::filesystem              ->  POSIX stat / realpath / mkdir
 * ============================================================ */
#include <ctype.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <pthread.h>
#include <time.h>

#ifdef USE_BLAS
#include <cblas.h>
#endif

/* ---------------- 小工具 ---------------- */
static void *xmalloc(size_t n) {
    void *volatile p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "out of memory\n"); exit(2); }
    return p;
}
static void *xrealloc(void *p, size_t n) {
    void *volatile q = realloc(p, n ? n : 1);
    if (!q) { fprintf(stderr, "out of memory\n"); exit(2); }
    return q;
}
static char *z_strndup(const char *s, size_t n) {
    char *r = xmalloc(n + 1);
    memcpy(r, s, n);
    r[n] = 0;
    return r;
}
static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *r = xmalloc(n);
    memcpy(r, s, n);
    return r;
}
static char *xfmt(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list aq;
    va_copy(aq, ap);
    int need = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (need < 0) need = 0;
    char *buf = xmalloc((size_t)need + 1);
    vsnprintf(buf, (size_t)need + 1, fmt, ap);
    va_end(ap);
    return buf;
}

/* ---------------- 动态数组 ---------------- */
typedef struct { void **d; int n, cap; } Vec;
static void vec_init(Vec *v) { v->d = NULL; v->n = v->cap = 0; }
static void vec_push(Vec *v, void *x) {
    if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->d = xrealloc(v->d, (size_t)v->cap * sizeof(void *)); }
    v->d[v->n++] = x;
}
__attribute__((unused)) static void *vec_get(Vec *v, int i) { return (i >= 0 && i < v->n) ? v->d[i] : NULL; }
static void vec_free(Vec *v) { free(v->d); v->d = NULL; v->n = v->cap = 0; }

/* ---------------- 动态字符串 ---------------- */
typedef struct { char *d; int n, cap; } SB;
static void sb_init(SB *s) { s->d = NULL; s->n = s->cap = 0; }
static void sb_need(SB *s, int extra) {
    if (s->n + extra + 1 > s->cap) {
        int c = s->cap ? s->cap : 32;
        while (c < s->n + extra + 1) c *= 2;
        s->d = xrealloc(s->d, (size_t)c);
        s->cap = c;
    }
}
static void sb_ch(SB *s, char c) { sb_need(s, 1); s->d[s->n++] = c; }
static void sb_str(SB *s, const char *p) {
    long n = (long)strlen(p);
    if (n <= 0) return;
    sb_need(s, (int)n);
    memcpy(s->d + s->n, p, (size_t)n);
    s->n += (int)n;
}
__attribute__((unused)) static void sb_mem(SB *s, const char *p, int n) { sb_need(s, n); memcpy(s->d + s->n, p, (size_t)n); s->n += n; }
static char *sb_take(SB *s) {
    sb_need(s, 0);
    if (!s->d) s->d = xmalloc(1);
    s->d[s->n] = 0;
    char *r = s->d;
    s->d = NULL; s->n = s->cap = 0;
    return r;
}
static char *sb_cstr(SB *s) {
    sb_need(s, 1);
    if (!s->d) s->d = xmalloc(1);
    s->d[s->n] = 0;
    return s->d;
}
static void sb_free(SB *s) { free(s->d); sb_init(s); }

/* ---------------- 哈希表 (char* key -> void* val) ---------------- */
typedef struct HME { struct HME *next; char *key; void *val; } HME;
typedef struct { HME **b; int nb, n; } HM;
static void hm_init(HM *m, int nb) {
    if (nb < 8) nb = 8;
    m->b = xmalloc((size_t)nb * sizeof(HME *));
    memset(m->b, 0, (size_t)nb * sizeof(HME *));
    m->nb = nb; m->n = 0;
}
static unsigned hm_hash(const char *s) {
    unsigned h = 2166136261u;
    while (*s) { h ^= (unsigned char)*s++; h *= 16777619u; }
    return h;
}
static void *hm_get(const HM *m, const char *k) {
    HME *e = m->b[hm_hash(k) % (unsigned)m->nb];
    while (e) { if (strcmp(e->key, k) == 0) return e->val; e = e->next; }
    return NULL;
}
static int hm_has(const HM *m, const char *k) {
    HME *e = m->b[hm_hash(k) % (unsigned)m->nb];
    while (e) { if (strcmp(e->key, k) == 0) return 1; e = e->next; }
    return 0;
}
/* 返回被替换掉的旧值（无则 NULL），键复制保存 */
static void *hm_put(HM *m, const char *k, void *v) {
    unsigned i = hm_hash(k) % (unsigned)m->nb;
    HME *e = m->b[i];
    while (e) {
        if (strcmp(e->key, k) == 0) { void *old = e->val; e->val = v; return old; }
        e = e->next;
    }
    e = xmalloc(sizeof(HME));
    e->key = xstrdup(k); e->val = v; e->next = m->b[i];
    m->b[i] = e; m->n++;
    return NULL;
}
static void hm_free(HM *m, void (*freeval)(void *)) {
    for (int i = 0; i < m->nb; i++) {
        HME *e = m->b[i];
        while (e) { HME *nx = e->next; free(e->key); if (freeval) freeval(e->val); free(e); e = nx; }
        m->b[i] = NULL;
    }
    free(m->b); m->b = NULL; m->n = 0;
}
#define HM_FOREACH(m, e) for (HME *e = (m)->b[0]; e; e = e->next)
/* 遍历所有桶 */
typedef struct { HM *m; int i; HME *e; } HMIt;
static void hm_it_next(HMIt *it) {
    if (it->e) it->e = it->e->next;
    while (!it->e && it->i < it->m->nb) { it->e = it->m->b[it->i++]; }
}
__attribute__((unused)) static void hm_it_begin(HMIt *it, HM *m) { it->m = m; it->i = 0; it->e = NULL; hm_it_next(it); }
__attribute__((unused)) static int hm_it_more(HMIt *it) { return it->e != NULL; }

/* ---------------- 错误处理：守卫栈替代 C++ 异常 ---------------- */
static jmp_buf *g_jb;
static char g_err[4096];
typedef struct Guard { jmp_buf jb; jmp_buf *prev; } Guard;

static void zerr(const char *fmt, ...) {
    char tmp[4096];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(tmp, sizeof tmp, fmt, ap);
    va_end(ap);
    /* 必须先写局部缓冲再拷贝：调用方可能正把 g_err 自身当参数传进来
       （zerr("%s", g_err) 重新抛出），直接 vsnprintf 到 g_err 是重叠读写 */
    memcpy(g_err, tmp, sizeof g_err);
    g_err[sizeof g_err - 1] = 0;
    if (g_jb) longjmp(*g_jb, 1);
    fprintf(stderr, "\n[ZincML error] %s\n", g_err);
    exit(1);
}
/* 重新抛出已保存的错误，不碰 g_err */
static void zreerr(void) {
    if (g_jb) longjmp(*g_jb, 1);
    fprintf(stderr, "\n[ZincML error] %s\n", g_err);
    exit(1);
}
/* 注意：setjmp 必须在“被保护的函数自己”的栈帧里展开成长宏。
   一旦包进 guard_push() 这种辅助函数，函数返回后 jmp_buf 指向的栈帧就失效，
   longjmp 回去是未定义行为（表现为错误被吞掉或直接段错误）。 */
#define GUARD_TRY(g) ((g).prev = g_jb, g_jb = &(g).jb, setjmp((g).jb))
static void guard_pop(Guard *g) { g_jb = g->prev; }

/* ---------------- 线程 ---------------- */
static int g_threads = 0;
static int get_threads(void) {
    if (g_threads > 0) return g_threads;
    const char *env = getenv("ZINC_THREADS");
    int n = env ? atoi(env) : 0;
    if (n <= 0) n = 1;
    if (n < 1) n = 1;
    g_threads = n;
    return g_threads;
}
typedef struct { int s, e; void (*fn)(int, int, void *); void *a; } Seg;
static void *seg_run(void *p) {
    Seg *g = (Seg *)p;
    g->fn(g->s, g->e, g->a);
    free(g);
    return NULL;
}
static void parallel_for(int n, void (*fn)(int, int, void *), void *a) {
    int T = get_threads();
    if (T <= 1 || n < 64) { fn(0, n, a); return; }
    int chunks = T < n ? T : n;
    if (chunks > 64) chunks = 64;
    pthread_t ids[64];
    int base = n / chunks, rem = n % chunks, start = 0, made = 0;
    for (int i = 0; i < chunks; i++) {
        int len = base + (i < rem ? 1 : 0);
        int end = start + len;
        Seg *g = xmalloc(sizeof(Seg));
        g->s = start; g->e = end; g->fn = fn; g->a = a;
        if (i == chunks - 1) { g->fn(g->s, g->e, g->a); free(g); }
        else if (pthread_create(&ids[made], NULL, seg_run, g) == 0) made++;
        else { g->fn(g->s, g->e, g->a); free(g); }
        start = end;
    }
    for (int i = 0; i < made; i++) pthread_join(ids[i], NULL);
}

/* ============================================================
 * Tensor + autograd
 * ============================================================ */
enum {
    OP_LEAF = 0, OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MATMUL, OP_TRANSPOSE,
    OP_RESHAPE, OP_SLICE, OP_CAT, OP_RELU, OP_SIGMOID, OP_TANH, OP_SOFTMAX,
    OP_SMASK, OP_LNORM, OP_EMB, OP_SUM, OP_MEAN, OP_MSE, OP_CE, OP_NEG
};

struct Tensor {
    int rc;
    int r, c;
    double *d, *g;
    int op;
    struct Tensor *in[3];
    /* 反向传播捕获的数据（替代 C++ 的 lambda 捕获） */
    double *aux;   int naux;    /* probs / mean,invstd / 目标 one-hot 等 */
    int *iaux;     int niaux;   /* 整数捕获（CE 的 target 等） */
    int m, k, n;               /* matmul 形状 */
    int a0, a1, c0, c1;        /* slice */
    int axis;
    double scal;
    /* AdamW 状态（原来放在 unordered_map<Tensor*,AdamState> 里） */
    double *am, *av;
    int at;
};
typedef struct Tensor Tensor;

static Tensor *t_new(int r, int c) {
    if (r < 0) r = 0;
    if (c < 0) c = 0;
    Tensor *t = xmalloc(sizeof(Tensor));
    memset(t, 0, sizeof(Tensor));
    t->rc = 1; t->r = r; t->c = c;
    size_t sz = (size_t)r * (size_t)c;
    t->d = xmalloc(sz * sizeof(double));
    memset(t->d, 0, sz * sizeof(double));
    t->g = NULL;
    return t;
}
static Tensor *t_ref(Tensor *t) { if (t) t->rc++; return t; }
static void t_unref(Tensor *t) {
    if (!t || --t->rc > 0) return;
    for (int i = 0; i < 3; i++) t_unref(t->in[i]);
    free(t->d); free(t->g); free(t->aux); free(t->iaux);
    free(t->am); free(t->av);
    free(t);
}
__attribute__((unused)) static Tensor *t_leaf(int r, int c, const double *d) {
    Tensor *t = t_new(r, c);
    if (d) memcpy(t->d, d, (size_t)r * c * sizeof(double));
    return t;
}
static Tensor *t_scalar(double v) { Tensor *t = t_new(1, 1); t->d[0] = v; return t; }
static double t_sv(const Tensor *t) {
    if (!t || t->r * t->c != 1) zerr("expected scalar");
    return t->d[0];
}
static double t_at(const Tensor *t, int i, int j) {
    if (t->r == 1 && t->c == 1) return t->d[0];
    if (t->r == 1) return t->d[j % t->c];
    if (t->c == 1) return t->d[i % t->r];
    return t->d[(size_t)i * t->c + j];
}
static void t_addg(Tensor *t, const double *g) {
    if (!t) return;
    size_t sz = (size_t)t->r * t->c;
    if (!t->g) { t->g = xmalloc(sz * sizeof(double)); memset(t->g, 0, sz * sizeof(double)); }
    for (size_t i = 0; i < sz; i++) t->g[i] += g[i];
}
static void t_zero(Tensor *t) {
    size_t sz = (size_t)t->r * t->c;
    if (!t->g) t->g = xmalloc(sz * sizeof(double));
    memset(t->g, 0, sz * sizeof(double));
}
/* 把 (R,C) 形状的梯度归约到 (ir,ic)（广播的反向） */
static void t_reduce(const double *g, int R, int C, int ir, int ic, double *out) {
    memset(out, 0, (size_t)ir * ic * sizeof(double));
    for (int i = 0; i < R; i++)
        for (int j = 0; j < C; j++) {
            int ii = (ir == 1) ? 0 : i;
            int jj = (ic == 1) ? 0 : j;
            out[(size_t)ii * ic + jj] += g[(size_t)i * C + j];
        }
}

/* ---- 前向 ---- */
static Tensor *t_elem(Tensor *a, Tensor *b, int op) {
    int R = a->r > b->r ? a->r : b->r;
    int C = a->c > b->c ? a->c : b->c;
    if (!((a->r == 1 || a->r == R) && (b->r == 1 || b->r == R) &&
          (a->c == 1 || a->c == C) && (b->c == 1 || b->c == C)))
        zerr("broadcast mismatch");
    Tensor *o = t_new(R, C);
    o->op = op; o->m = R; o->k = C;
    o->in[0] = t_ref(a); o->in[1] = t_ref(b);
    for (int i = 0; i < R; i++)
        for (int j = 0; j < C; j++) {
            double x = t_at(a, i, j), y = t_at(b, i, j), v = 0;
            if (op == OP_ADD) v = x + y;
            else if (op == OP_SUB) v = x - y;
            else if (op == OP_MUL) v = x * y;
            else v = x / y;
            o->d[(size_t)i * C + j] = v;
        }
    return o;
}
static Tensor *t_neg(Tensor *a) {
    Tensor *o = t_new(a->r, a->c);
    o->op = OP_NEG; o->m = a->r; o->k = a->c;
    o->in[0] = t_ref(a);
    size_t sz = (size_t)a->r * a->c;
    for (size_t i = 0; i < sz; i++) o->d[i] = -a->d[i];
    return o;
}

typedef struct { int M, N, K; const double *A, *B; double *O; } MM;
static void mm_rows(int i0, int i1, void *arg) {
    MM *p = (MM *)arg;
    for (int i = i0; i < i1; i++)
        for (int j = 0; j < p->N; j++) {
            double s = 0;
            for (int k = 0; k < p->K; k++) s += p->A[(size_t)i * p->K + k] * p->B[(size_t)k * p->N + j];
            p->O[(size_t)i * p->N + j] = s;
        }
}
static Tensor *t_matmul(Tensor *a, Tensor *b) {
    if (a->c != b->r) zerr("matmul shape mismatch");
    int M = a->r, K = a->c, N = b->c;
    Tensor *o = t_new(M, N);
    o->op = OP_MATMUL; o->m = M; o->k = K; o->n = N;
    o->in[0] = t_ref(a); o->in[1] = t_ref(b);
#ifdef USE_BLAS
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, N, K, 1.0,
                a->d, K, b->d, N, 0.0, o->d, N);
#else
    MM ctx = { M, N, K, a->d, b->d, o->d };
    parallel_for(M, mm_rows, &ctx);
#endif
    return o;
}
static Tensor *t_transpose(Tensor *a) {
    Tensor *o = t_new(a->c, a->r);
    o->op = OP_TRANSPOSE; o->m = a->r; o->k = a->c;
    o->in[0] = t_ref(a);
    for (int i = 0; i < a->r; i++)
        for (int j = 0; j < a->c; j++)
            o->d[(size_t)j * a->r + i] = a->d[(size_t)i * a->c + j];
    return o;
}
static Tensor *t_reshape(Tensor *x, int r, int c) {
    if ((size_t)r * c != (size_t)x->r * x->c) zerr("reshape size mismatch");
    Tensor *o = t_new(r, c);
    o->op = OP_RESHAPE; o->m = x->r; o->k = x->c;
    o->in[0] = t_ref(x);
    memcpy(o->d, x->d, (size_t)r * c * sizeof(double));
    return o;
}
static Tensor *t_slice(Tensor *x, int r0, int r1, int c0, int c1) {
    if (r0 < 0) r0 = 0;
    if (c0 < 0) c0 = 0;
    if (r1 < 0) r1 = x->r;
    if (c1 < 0) c1 = x->c;
    if (r0 >= r1 || c0 >= c1 || r1 > x->r || c1 > x->c) zerr("slice range invalid");
    int R = r1 - r0, C = c1 - c0;
    Tensor *o = t_new(R, C);
    o->op = OP_SLICE; o->a0 = r0; o->a1 = r1; o->c0 = c0; o->c1 = c1;
    o->m = x->r; o->k = x->c;
    o->in[0] = t_ref(x);
    for (int i = 0; i < R; i++)
        for (int j = 0; j < C; j++)
            o->d[(size_t)i * C + j] = x->d[(size_t)(r0 + i) * x->c + (c0 + j)];
    return o;
}
static Tensor *t_cat(Tensor *a, Tensor *b, int axis) {
    Tensor *o;
    if (axis == 0) {
        if (a->c != b->c) zerr("cat axis=0 col mismatch");
        o = t_new(a->r + b->r, a->c);
        memcpy(o->d, a->d, (size_t)a->r * a->c * sizeof(double));
        memcpy(o->d + (size_t)a->r * a->c, b->d, (size_t)b->r * b->c * sizeof(double));
    } else {
        if (a->r != b->r) zerr("cat axis=1 row mismatch");
        o = t_new(a->r, a->c + b->c);
        int C = a->c + b->c;
        for (int i = 0; i < a->r; i++) {
            memcpy(o->d + (size_t)i * C, a->d + (size_t)i * a->c, (size_t)a->c * sizeof(double));
            memcpy(o->d + (size_t)i * C + a->c, b->d + (size_t)i * b->c, (size_t)b->c * sizeof(double));
        }
        o->k = a->c; o->n = b->c;
    }
    o->op = OP_CAT; o->axis = axis; o->m = a->r;
    o->in[0] = t_ref(a); o->in[1] = t_ref(b);
    return o;
}
static Tensor *t_relu(Tensor *x) {
    Tensor *o = t_new(x->r, x->c);
    o->op = OP_RELU; o->in[0] = t_ref(x);
    size_t sz = (size_t)x->r * x->c;
    for (size_t i = 0; i < sz; i++) o->d[i] = x->d[i] > 0 ? x->d[i] : 0.0;
    return o;
}
static Tensor *t_sigmoid(Tensor *x) {
    Tensor *o = t_new(x->r, x->c);
    o->op = OP_SIGMOID; o->in[0] = t_ref(x);
    size_t sz = (size_t)x->r * x->c;
    for (size_t i = 0; i < sz; i++) o->d[i] = 1.0 / (1.0 + exp(-x->d[i]));
    return o;
}
static Tensor *t_tanh(Tensor *x) {
    Tensor *o = t_new(x->r, x->c);
    o->op = OP_TANH; o->in[0] = t_ref(x);
    size_t sz = (size_t)x->r * x->c;
    for (size_t i = 0; i < sz; i++) o->d[i] = tanh(x->d[i]);
    return o;
}
static void softmax_rows(const Tensor *x, const double *mask, double *out) {
    for (int i = 0; i < x->r; i++) {
        double mx = -1e300;
        for (int j = 0; j < x->c; j++) {
            double v = (!mask || mask[(size_t)i * x->c + j] > 0.5) ? x->d[(size_t)i * x->c + j] : -1e300;
            if (v > mx) mx = v;
        }
        double sum = 0;
        for (int j = 0; j < x->c; j++) {
            double v = (!mask || mask[(size_t)i * x->c + j] > 0.5) ? x->d[(size_t)i * x->c + j] : -1e300;
            double e = exp(v - mx);
            out[(size_t)i * x->c + j] = e;
            sum += e;
        }
        for (int j = 0; j < x->c; j++) out[(size_t)i * x->c + j] /= sum;
    }
}
static Tensor *t_softmax(Tensor *x) {
    Tensor *o = t_new(x->r, x->c);
    o->op = OP_SOFTMAX; o->in[0] = t_ref(x);
    o->naux = (int)((size_t)x->r * x->c);
    o->aux = xmalloc((size_t)o->naux * sizeof(double));
    softmax_rows(x, NULL, o->aux);
    memcpy(o->d, o->aux, (size_t)o->naux * sizeof(double));
    return o;
}
static Tensor *t_softmax_mask(Tensor *x, Tensor *mask) {
    if (x->r != mask->r || x->c != mask->c) zerr("softmax_mask shape mismatch");
    Tensor *o = t_new(x->r, x->c);
    o->op = OP_SMASK; o->in[0] = t_ref(x); o->in[1] = t_ref(mask);
    o->naux = (int)((size_t)x->r * x->c);
    o->aux = xmalloc((size_t)o->naux * sizeof(double));
    softmax_rows(x, mask->d, o->aux);
    memcpy(o->d, o->aux, (size_t)o->naux * sizeof(double));
    return o;
}
static Tensor *t_layernorm(Tensor *x, Tensor *gamma, Tensor *beta, double eps) {
    int R = x->r, C = x->c;
    if (gamma->r * gamma->c != C || beta->r * beta->c != C) zerr("layernorm shape mismatch");
    Tensor *o = t_new(R, C);
    o->op = OP_LNORM; o->m = R; o->k = C; o->scal = eps;
    o->in[0] = t_ref(x); o->in[1] = t_ref(gamma); o->in[2] = t_ref(beta);
    o->naux = 2 * R;
    o->aux = xmalloc((size_t)2 * R * sizeof(double));
    double *mean = o->aux, *inv = o->aux + R;
    for (int i = 0; i < R; i++) {
        double mm = 0;
        for (int j = 0; j < C; j++) mm += x->d[(size_t)i * C + j];
        mm /= C;
        double vv = 0;
        for (int j = 0; j < C; j++) { double dd = x->d[(size_t)i * C + j] - mm; vv += dd * dd; }
        vv /= C;
        mean[i] = mm; inv[i] = 1.0 / sqrt(vv + eps);
    }
    for (int i = 0; i < R; i++)
        for (int j = 0; j < C; j++) {
            double xn = (x->d[(size_t)i * C + j] - mean[i]) * inv[i];
            o->d[(size_t)i * C + j] = xn * gamma->d[j] + beta->d[j];
        }
    return o;
}
static Tensor *t_embedding(Tensor *table, Tensor *idx) {
    int V = table->r, D = table->c;
    int T = idx->r * idx->c;
    Tensor *o = t_new(T, D);
    o->op = OP_EMB; o->m = T; o->k = D; o->n = V;
    o->in[0] = t_ref(table); o->in[1] = t_ref(idx);
    o->niaux = T;
    o->iaux = xmalloc((size_t)T * sizeof(int));
    for (int t = 0; t < T; t++) {
        int id = (int)llround(idx->d[t]);
        if (id < 0 || id >= V) zerr("embedding index out of range");
        o->iaux[t] = id;
        for (int j = 0; j < D; j++) o->d[(size_t)t * D + j] = table->d[(size_t)id * D + j];
    }
    return o;
}
static Tensor *t_sum(Tensor *x, int axis) {
    Tensor *o;
    if (axis == -1) {
        o = t_new(1, 1);
        double s = 0;
        for (size_t i = 0; i < (size_t)x->r * x->c; i++) s += x->d[i];
        o->d[0] = s;
    } else if (axis == 0) {
        o = t_new(1, x->c);
        for (int i = 0; i < x->r; i++)
            for (int j = 0; j < x->c; j++) o->d[j] += x->d[(size_t)i * x->c + j];
    } else if (axis == 1) {
        o = t_new(x->r, 1);
        for (int i = 0; i < x->r; i++) {
            double s = 0;
            for (int j = 0; j < x->c; j++) s += x->d[(size_t)i * x->c + j];
            o->d[i] = s;
        }
    } else zerr("bad sum axis");
    o->op = OP_SUM; o->axis = axis; o->m = x->r; o->k = x->c;
    o->in[0] = t_ref(x);
    return o;
}
static Tensor *t_mean(Tensor *x, int axis) {
    double nn;
    if (axis == -1) nn = (double)((size_t)x->r * x->c);
    else if (axis == 0) nn = (double)x->r;
    else if (axis == 1) nn = (double)x->c;
    else { zerr("bad mean axis"); return NULL; }
    Tensor *s = t_sum(x, axis);
    Tensor *inv = t_scalar(1.0 / nn);
    Tensor *o = t_elem(s, inv, OP_MUL);
    t_unref(s); t_unref(inv);
    return o;
}
static Tensor *t_argmax(Tensor *x, int axis) {
    Tensor *o;
    if (axis == -1) {
        o = t_new(1, 1);
        int bi = 0; double bv = -1e300;
        for (int i = 0; i < x->r * x->c; i++) if (x->d[i] > bv) { bv = x->d[i]; bi = i; }
        o->d[0] = (double)bi;
    } else if (axis == 1) {
        o = t_new(x->r, 1);
        for (int i = 0; i < x->r; i++) {
            int bi = 0; double bv = -1e300;
            for (int j = 0; j < x->c; j++) if (x->d[(size_t)i * x->c + j] > bv) { bv = x->d[(size_t)i * x->c + j]; bi = j; }
            o->d[i] = (double)bi;
        }
    } else if (axis == 0) {
        o = t_new(1, x->c);
        for (int j = 0; j < x->c; j++) {
            int bi = 0; double bv = -1e300;
            for (int i = 0; i < x->r; i++) if (x->d[(size_t)i * x->c + j] > bv) { bv = x->d[(size_t)i * x->c + j]; bi = i; }
            o->d[j] = (double)bi;
        }
    } else { zerr("bad argmax axis"); return NULL; }
    return o;
}
static Tensor *t_mse(Tensor *p, Tensor *tgt) {
    if (p->r != tgt->r || p->c != tgt->c) zerr("mse shape mismatch");
    Tensor *o = t_new(1, 1);
    o->op = OP_MSE; o->m = p->r; o->k = p->c;
    o->in[0] = t_ref(p); o->in[1] = t_ref(tgt);
    double nn = (double)((size_t)p->r * p->c);
    o->scal = nn;
    double s = 0;
    for (size_t i = 0; i < (size_t)p->r * p->c; i++) { double dd = p->d[i] - tgt->d[i]; s += dd * dd; }
    o->d[0] = s / nn;
    return o;
}
static Tensor *t_cross_entropy(Tensor *logits, Tensor *target) {
    if (logits->r != target->r || target->c != 1) zerr("cross_entropy expects logits [B,C] target [B,1]");
    int B = logits->r, C = logits->c;
    int *tg = xmalloc((size_t)B * sizeof(int));
    for (int i = 0; i < B; i++) {
        int v = (int)llround(target->d[(size_t)i * target->c]);
        if (v < 0 || v >= C) { free(tg); zerr("target out of range"); }
        tg[i] = v;
    }
    Tensor *o = t_new(1, 1);
    o->op = OP_CE; o->m = B; o->k = C;
    o->in[0] = t_ref(logits); o->in[1] = t_ref(target);
    o->niaux = B;
    o->iaux = tg;
    int np = B * C;
    o->aux = xmalloc((size_t)np * sizeof(double));
    double loss = 0;
    for (int i = 0; i < B; i++) {
        double mx = -1e300;
        for (int j = 0; j < C; j++) if (logits->d[(size_t)i * C + j] > mx) mx = logits->d[(size_t)i * C + j];
        double sum = 0;
        for (int j = 0; j < C; j++) {
            double e = exp(logits->d[(size_t)i * C + j] - mx);
            o->aux[(size_t)i * C + j] = e; sum += e;
        }
        for (int j = 0; j < C; j++) o->aux[(size_t)i * C + j] /= sum;
        loss += -log(o->aux[(size_t)i * C + tg[i]] + 1e-12);
    }
    o->d[0] = loss / B;
    return o;
}

/* ---- 反向传播分派（替代 std::function 闭包） ---- */
static void t_bw(Tensor *o, const double *g) {
    Tensor *a = o->in[0], *b = o->in[1];
    switch (o->op) {
    case OP_ADD: {
        double *t1 = xmalloc((size_t)a->r * a->c * sizeof(double));
        t_reduce(g, o->m, o->k, a->r, a->c, t1); t_addg(a, t1); free(t1);
        double *t2 = xmalloc((size_t)b->r * b->c * sizeof(double));
        t_reduce(g, o->m, o->k, b->r, b->c, t2); t_addg(b, t2); free(t2);
        break;
    }
    case OP_SUB: {
        double *t1 = xmalloc((size_t)a->r * a->c * sizeof(double));
        t_reduce(g, o->m, o->k, a->r, a->c, t1); t_addg(a, t1); free(t1);
        size_t sz = (size_t)b->r * b->c;
        double *t2 = xmalloc(sz * sizeof(double));
        t_reduce(g, o->m, o->k, b->r, b->c, t2);
        for (size_t i = 0; i < sz; i++) t2[i] = -t2[i];
        t_addg(b, t2); free(t2);
        break;
    }
    case OP_MUL: {
        size_t sza = (size_t)a->r * a->c, szb = (size_t)b->r * b->c;
        double *da = xmalloc(sza * sizeof(double)), *db = xmalloc(szb * sizeof(double));
        for (int i = 0; i < o->m; i++)
            for (int j = 0; j < o->k; j++) {
                double gv = g[(size_t)i * o->k + j];
                double x = t_at(a, i, j), y = t_at(b, i, j);
                size_t ai = (size_t)(a->r == 1 ? 0 : i) * a->c + (a->c == 1 ? 0 : j);
                size_t bi = (size_t)(b->r == 1 ? 0 : i) * b->c + (b->c == 1 ? 0 : j);
                da[ai] += gv * y;
                db[bi] += gv * x;
            }
        t_addg(a, da); t_addg(b, db);
        free(da); free(db);
        break;
    }
    case OP_DIV: {
        size_t sza = (size_t)a->r * a->c, szb = (size_t)b->r * b->c;
        double *da = xmalloc(sza * sizeof(double)), *db = xmalloc(szb * sizeof(double));
        memset(da, 0, sza * sizeof(double)); memset(db, 0, szb * sizeof(double));
        for (int i = 0; i < o->m; i++)
            for (int j = 0; j < o->k; j++) {
                double gv = g[(size_t)i * o->k + j];
                double x = t_at(a, i, j), y = t_at(b, i, j);
                size_t ai = (size_t)(a->r == 1 ? 0 : i) * a->c + (a->c == 1 ? 0 : j);
                size_t bi = (size_t)(b->r == 1 ? 0 : i) * b->c + (b->c == 1 ? 0 : j);
                da[ai] += gv / y;
                db[bi] += -gv * x / (y * y);
            }
        t_addg(a, da); t_addg(b, db);
        free(da); free(db);
        break;
    }
    case OP_NEG: {
        size_t sz = (size_t)a->r * a->c;
        double *dx = xmalloc(sz * sizeof(double));
        for (size_t i = 0; i < sz; i++) dx[i] = -g[i];
        t_addg(a, dx); free(dx);
        break;
    }
    case OP_MATMUL: {
        int M = o->m, K = o->k, N = o->n;
        double *da = xmalloc((size_t)M * K * sizeof(double));
        double *db = xmalloc((size_t)K * N * sizeof(double));
#ifdef USE_BLAS
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, K, N, 1.0, g, N, b->d, N, 0.0, da, K);
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, K, N, M, 1.0, a->d, K, g, N, 0.0, db, N);
#else
        for (int i = 0; i < M; i++)
            for (int k = 0; k < K; k++) {
                double s = 0;
                for (int j = 0; j < N; j++) s += g[(size_t)i * N + j] * b->d[(size_t)k * N + j];
                da[(size_t)i * K + k] = s;
            }
        for (int k = 0; k < K; k++)
            for (int j = 0; j < N; j++) {
                double s = 0;
                for (int i = 0; i < M; i++) s += a->d[(size_t)i * K + k] * g[(size_t)i * N + j];
                db[(size_t)k * N + j] = s;
            }
#endif
        t_addg(a, da); t_addg(b, db);
        free(da); free(db);
        break;
    }
    case OP_TRANSPOSE: {
        double *da = xmalloc((size_t)a->r * a->c * sizeof(double));
        for (int i = 0; i < a->r; i++)
            for (int j = 0; j < a->c; j++)
                da[(size_t)i * a->c + j] = g[(size_t)j * a->r + i];
        t_addg(a, da); free(da);
        break;
    }
    case OP_RESHAPE:
        t_addg(a, g);
        break;
    case OP_SLICE: {
        if (!a->g) t_zero(a);
        int R = o->a1 - o->a0, C = o->c1 - o->c0;
        for (int i = 0; i < R; i++)
            for (int j = 0; j < C; j++)
                a->g[(size_t)(o->a0 + i) * a->c + (o->c0 + j)] += g[(size_t)i * C + j];
        break;
    }
    case OP_CAT: {
        if (o->axis == 0) {
            double *ga = xmalloc((size_t)a->r * a->c * sizeof(double));
            double *gb = xmalloc((size_t)b->r * b->c * sizeof(double));
            memcpy(ga, g, (size_t)a->r * a->c * sizeof(double));
            memcpy(gb, g + (size_t)a->r * a->c, (size_t)b->r * b->c * sizeof(double));
            t_addg(a, ga); t_addg(b, gb);
            free(ga); free(gb);
        } else {
            int C = o->k + o->n;
            double *ga = xmalloc((size_t)a->r * a->c * sizeof(double));
            double *gb = xmalloc((size_t)b->r * b->c * sizeof(double));
            for (int i = 0; i < a->r; i++) {
                memcpy(ga + (size_t)i * a->c, g + (size_t)i * C, (size_t)a->c * sizeof(double));
                memcpy(gb + (size_t)i * b->c, g + (size_t)i * C + a->c, (size_t)b->c * sizeof(double));
            }
            t_addg(a, ga); t_addg(b, gb);
            free(ga); free(gb);
        }
        break;
    }
    case OP_RELU: {
        size_t sz = (size_t)a->r * a->c;
        double *dx = xmalloc(sz * sizeof(double));
        for (size_t i = 0; i < sz; i++) dx[i] = a->d[i] > 0 ? g[i] : 0.0;
        t_addg(a, dx); free(dx);
        break;
    }
    case OP_SIGMOID: {
        size_t sz = (size_t)a->r * a->c;
        double *dx = xmalloc(sz * sizeof(double));
        for (size_t i = 0; i < sz; i++) { double s = o->d[i]; dx[i] = g[i] * s * (1.0 - s); }
        t_addg(a, dx); free(dx);
        break;
    }
    case OP_TANH: {
        size_t sz = (size_t)a->r * a->c;
        double *dx = xmalloc(sz * sizeof(double));
        for (size_t i = 0; i < sz; i++) { double tv = o->d[i]; dx[i] = g[i] * (1.0 - tv * tv); }
        t_addg(a, dx); free(dx);
        break;
    }
    case OP_SOFTMAX:
    case OP_SMASK: {
        int R = a->r, C = a->c;
        double *dx = xmalloc((size_t)R * C * sizeof(double));
        for (int i = 0; i < R; i++) {
            double dot = 0;
            for (int j = 0; j < C; j++) dot += g[(size_t)i * C + j] * o->aux[(size_t)i * C + j];
            for (int j = 0; j < C; j++) {
                double s = o->aux[(size_t)i * C + j];
                double v = s * (g[(size_t)i * C + j] - dot);
                if (o->op == OP_SMASK && b->d[(size_t)i * C + j] <= 0.5) v = 0.0;
                dx[(size_t)i * C + j] = v;
            }
        }
        t_addg(a, dx); free(dx);
        break;
    }
    case OP_LNORM: {
        int R = o->m, C = o->k;
        double *mean = o->aux, *inv = o->aux + R;
        double *dx = xmalloc((size_t)R * C * sizeof(double));
        double *dg = xmalloc((size_t)C * sizeof(double));
        double *db = xmalloc((size_t)C * sizeof(double));
        memset(dg, 0, (size_t)C * sizeof(double));
        memset(db, 0, (size_t)C * sizeof(double));
        for (int i = 0; i < R; i++) {
            double s1 = 0, s2 = 0;
            for (int j = 0; j < C; j++) {
                double xn = (a->d[(size_t)i * C + j] - mean[i]) * inv[i];
                double dy = g[(size_t)i * C + j];
                double dxhat = dy * b->d[j];
                s1 += dxhat; s2 += dxhat * xn;
                dg[j] += dy * xn; db[j] += dy;
            }
            for (int j = 0; j < C; j++) {
                double xn = (a->d[(size_t)i * C + j] - mean[i]) * inv[i];
                double dy = g[(size_t)i * C + j];
                double dxhat = dy * b->d[j];
                dx[(size_t)i * C + j] = (dxhat - s1 / C - xn * s2 / C) * inv[i];
            }
        }
        t_addg(a, dx); t_addg(b, dg); t_addg(o->in[2], db);
        free(dx); free(dg); free(db);
        break;
    }
    case OP_EMB: {
        Tensor *idx = b;
        (void)idx;
        int T = o->m, D = o->k;
        double *dt = xmalloc((size_t)a->r * a->c * sizeof(double));
        memset(dt, 0, (size_t)a->r * a->c * sizeof(double));
        for (int t = 0; t < T; t++) {
            int id = o->iaux[t];
            for (int j = 0; j < D; j++) dt[(size_t)id * D + j] += g[(size_t)t * D + j];
        }
        t_addg(a, dt); free(dt);
        break;
    }
    case OP_SUM: {
        int R = o->m, C = o->k;
        double *dx = xmalloc((size_t)R * C * sizeof(double));
        if (o->axis == -1) { for (size_t i = 0; i < (size_t)R * C; i++) dx[i] = g[0]; }
        else if (o->axis == 0) { for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) dx[(size_t)i * C + j] = g[j]; }
        else { for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) dx[(size_t)i * C + j] = g[i]; }
        t_addg(a, dx); free(dx);
        break;
    }
    case OP_MEAN:
        /* mean = sum * (1/n)，链上已含 MUL 节点，这里不该被调用 */
        break;
    case OP_MSE: {
        double nn = o->scal;
        size_t sz = (size_t)a->r * a->c;
        double *dp = xmalloc(sz * sizeof(double)), *dt = xmalloc(sz * sizeof(double));
        for (size_t i = 0; i < sz; i++) {
            double dd = a->d[i] - b->d[i];
            dp[i] = g[0] * 2.0 * dd / nn;
            dt[i] = -g[0] * 2.0 * dd / nn;
        }
        t_addg(a, dp); t_addg(b, dt);
        free(dp); free(dt);
        break;
    }
    case OP_CE: {
        int B = o->m, C = o->k;
        double dl = g[0] / B;
        double *dx = xmalloc((size_t)B * C * sizeof(double));
        for (int i = 0; i < B; i++)
            for (int j = 0; j < C; j++) {
                double p = o->aux[(size_t)i * C + j];
                double onehot = (j == o->iaux[i]) ? 1.0 : 0.0;
                dx[(size_t)i * C + j] = dl * (p - onehot);
            }
        t_addg(a, dx); free(dx);
        break;
    }
    default: break;
    }
}

/* ---- 拓扑排序 + 反向 ---- */
typedef struct { Vec topo; HM vis; } Topo;
static void dfs_topo(Tensor *t, Vec *topo, HM *vis) {
    if (!t) return;
    char key[32];
    snprintf(key, sizeof key, "%p", (void *)t);
    if (hm_has(vis, key)) return;
    hm_put(vis, key, (void *)1);
    for (int i = 0; i < 3; i++) if (t->in[i]) dfs_topo(t->in[i], topo, vis);
    vec_push(topo, t);
}
static void backward(Tensor *loss) {
    Vec topo; vec_init(&topo);
    HM vis; hm_init(&vis, 64);
    dfs_topo(loss, &topo, &vis);
    /* 注意：这里只分配不清零，否则 grad-accum 的多轮累加会被冲掉 */
    for (int i = 0; i < topo.n; i++) {
        Tensor *t = (Tensor *)topo.d[i];
        size_t sz = (size_t)t->r * t->c;
        if (!t->g) t->g = xmalloc(sz * sizeof(double));
        if (t == loss) { memset(t->g, 0, sz * sizeof(double)); t->g[0] = 1.0; }
    }
    for (int i = topo.n - 1; i >= 0; i--) {
        Tensor *t = (Tensor *)topo.d[i];
        if (t->op != OP_LEAF && t->g) t_bw(t, t->g);
    }
    vec_free(&topo);
    hm_free(&vis, NULL);
}
static void walk_all(Tensor *t, HM *vis, Vec *out) {
    if (!t) return;
    char key[32];
    snprintf(key, sizeof key, "%p", (void *)t);
    if (hm_has(vis, key)) return;
    hm_put(vis, key, (void *)1);
    vec_push(out, t);
    for (int i = 0; i < 3; i++) if (t->in[i]) walk_all(t->in[i], vis, out);
}
static void zero_grad(Tensor *t) {
    HM vis; hm_init(&vis, 64);
    Vec all; vec_init(&all);
    walk_all(t, &vis, &all);
    for (int i = 0; i < all.n; i++) t_zero((Tensor *)all.d[i]);
    vec_free(&all);
    hm_free(&vis, NULL);
}
static void sgd_step(Tensor *t, double lr) {
    if (!t->g) return;
    size_t sz = (size_t)t->r * t->c;
    for (size_t i = 0; i < sz; i++) t->d[i] -= lr * t->g[i];
}
static void adamw_step(Tensor *t, double lr, double b1, double b2, double eps, double wd) {
    if (!t->g) return;
    size_t sz = (size_t)t->r * t->c;
    if (!t->am) { t->am = xmalloc(sz * sizeof(double)); t->av = xmalloc(sz * sizeof(double)); memset(t->am, 0, sz * sizeof(double)); memset(t->av, 0, sz * sizeof(double)); t->at = 0; }
    t->at += 1;
    double bc1 = 1.0 - pow(b1, t->at), bc2 = 1.0 - pow(b2, t->at);
    for (size_t i = 0; i < sz; i++) {
        double gg = t->g[i];
        t->am[i] = b1 * t->am[i] + (1.0 - b1) * gg;
        t->av[i] = b2 * t->av[i] + (1.0 - b2) * gg * gg;
        double mh = t->am[i] / bc1, vh = t->av[i] / bc2;
        t->d[i] -= lr * (mh / (sqrt(vh) + eps) + wd * t->d[i]);
    }
}
static double grad_norm_sq(Tensor *t) {
    if (!t->g) return 0;
    double s = 0;
    size_t sz = (size_t)t->r * t->c;
    for (size_t i = 0; i < sz; i++) s += t->g[i] * t->g[i];
    return s;
}
static void scale_grad(Tensor *t, double sc) {
    if (!t->g) return;
    size_t sz = (size_t)t->r * t->c;
    for (size_t i = 0; i < sz; i++) t->g[i] *= sc;
}

/* ---------------- 随机数（复刻 mt19937 + normal 的用法，这里用 rand 足够） ---------------- */
static double rnd_normal(double sd) {
    double u1 = (double)rand() / ((double)RAND_MAX + 1.0);
    double u2 = (double)rand() / ((double)RAND_MAX + 1.0);
    if (u1 < 1e-12) u1 = 1e-12;
    return sd * sqrt(-2.0 * log(u1)) * cos(2.0 * 3.1415926535897931 * u2);
}

/* ---------------- 路径工具（POSIX，不用 std::filesystem） ---------------- */
static const char *ZML_DEFAULT_SHARE = "/data/data/com.termux/files/usr/share/zml";
static int path_exists(const char *p) { struct stat st; return p && *p && stat(p, &st) == 0; }
static int path_is_file(const char *p) { struct stat st; return p && *p && stat(p, &st) == 0 && S_ISREG(st.st_mode); }
static long long path_size(const char *p) { struct stat st; return (p && *p && stat(p, &st) == 0 && S_ISREG(st.st_mode)) ? (long long)st.st_size : -1; }
static char *path_abs(const char *p) {
    char buf[4096];
    if (!p || !*p) return xstrdup("");
    if (realpath(p, buf)) return xstrdup(buf);
    return xstrdup(p);
}
static char *path_parent(const char *p) {
    const char *s = strrchr(p, '/');
    if (!s) return xstrdup(".");
    if (s == p) return xstrdup("/");
    return z_strndup(p, (size_t)(s - p));
}
static const char *path_base(const char *p) {
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}
static int path_make_dirs(const char *p) {
    if (!p || !*p || path_exists(p)) return 1;
    char *par = path_parent(p);
    if (strcmp(par, p) != 0 && *par && !path_exists(par)) {
        int ok = path_make_dirs(par);
        free(par);
        if (!ok) return 0;
    } else free(par);
    mkdir(p, 0755);
    return path_exists(p);
}
static char *read_file_all(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 0) sz = 0;
    char *buf = xmalloc((size_t)sz + 1);
    size_t rd = fread(buf, 1, (size_t)sz, f);
    buf[rd] = 0;
    fclose(f);
    return buf;
}
/* ============================================================
 * 第二部分：AST / 词法器 / 语法器
 * C++ 版用继承 + dynamic_pointer_cast，这里换成标签联合体
 * ============================================================ */
typedef enum { TK_NUM, TK_STR, TK_NAME, TK_SYM, TK_END } TK;
typedef struct { TK k; char *s; double n; int line; } Tok;

typedef enum {
    N_NUM, N_STR, N_VAR, N_NIL, N_BOOL, N_TABLE, N_FIELD, N_FUNC, N_UN, N_BIN,
    N_INDEX, N_CALL,
    S_LOCAL, S_ASSIGN, S_EXPR, S_BLOCK, S_IF, S_WHILE, S_FOR, S_RETURN, S_BREAK,
    S_DO, S_IMPORT, S_EXPORT
} NT;

typedef struct Node {
    NT t;
    int line;
    double num;              /* N_NUM / N_BOOL */
    char *s, *s2;            /* 名字 / 运算符 / import 路径与别名 */
    struct Node *a, *b, *c;  /* 子节点 */
    Vec kids;                /* 语句列表 / 实参 / 表字段 */
    Vec names;               /* 形参名 (char*) */
} Node;

static Node *nd(NT t, int line) {
    Node *n = xmalloc(sizeof(Node));
    memset(n, 0, sizeof(Node));
    n->t = t; n->line = line;
    vec_init(&n->kids); vec_init(&n->names);
    return n;
}

/* ---------------- 词法 ---------------- */
static int is_id0(char c) {
    unsigned char u = (unsigned char)c;
    return isalpha(u) || u == '_' || u >= 0x80;   /* UTF-8 高位字节：支持中文标识符 */
}
static int is_idch(char c) {
    unsigned char u = (unsigned char)c;
    return isalnum(u) || u == '_' || u >= 0x80;
}

static void push_tok(Vec *out, TK k, const char *s, double n, int line) {
    Tok *t = xmalloc(sizeof(Tok));
    t->k = k; t->s = xstrdup(s); t->n = n; t->line = line;
    vec_push(out, t);
}

static void lex_src(const char *src, Vec *out) {
    size_t i = 0, len = strlen(src);
    int line = 1;

    while (i < len) {
        char c = src[i];

        if (c == '\n') { line++; i++; continue; }
        if (isspace((unsigned char)c)) { i++; continue; }

        /* 注释 -- 与 --[[ ]] */
        if (c == '-' && i + 1 < len && src[i + 1] == '-') {
            i += 2;
            if (i + 1 < len && src[i] == '[' && src[i + 1] == '[') {
                i += 2;
                while (i + 1 < len && !(src[i] == ']' && src[i + 1] == ']')) {
                    if (src[i] == '\n') line++;
                    i++;
                }
                if (i + 1 < len) i += 2;
            } else {
                while (i < len && src[i] != '\n') i++;
            }
            continue;
        }

        /* 数字 */
        if (isdigit((unsigned char)c) ||
            (c == '.' && i + 1 < len && isdigit((unsigned char)src[i + 1]))) {
            size_t j = i; int dot = 0;
            while (j < len) {
                char ch = src[j];
                if (isdigit((unsigned char)ch)) j++;
                else if (ch == '.' && !dot) { dot = 1; j++; }
                else break;
            }
            if (j < len && (src[j] == 'e' || src[j] == 'E')) {
                size_t k = j + 1;
                if (k < len && (src[k] == '+' || src[k] == '-')) k++;
                if (k < len && isdigit((unsigned char)src[k])) {
                    while (k < len && isdigit((unsigned char)src[k])) k++;
                    j = k;
                }
            }
            char *txt = z_strndup(src + i, j - i);
            Tok *t = xmalloc(sizeof(Tok));
            t->k = TK_NUM; t->s = txt; t->n = atof(txt); t->line = line;
            vec_push(out, t);
            i = j;
            continue;
        }

        /* 标识符 / 关键字 */
        if (is_id0(c)) {
            size_t j = i;
            while (j < len && is_idch(src[j])) j++;
            char *txt = z_strndup(src + i, j - i);
            Tok *t = xmalloc(sizeof(Tok));
            t->k = TK_NAME; t->s = txt; t->n = 0; t->line = line;
            vec_push(out, t);
            i = j;
            continue;
        }

        /* 字符串 */
        if (c == '"' || c == '\'') {
            char q = c; i++;
            SB sb; sb_init(&sb);
            while (i < len && src[i] != q) {
                if (src[i] == '\\' && i + 1 < len) {
                    char e = src[++i];
                    if (e == 'n') sb_ch(&sb, '\n');
                    else if (e == 't') sb_ch(&sb, '\t');
                    else if (e == 'r') sb_ch(&sb, '\r');
                    else sb_ch(&sb, e);
                    i++;
                } else {
                    if (src[i] == '\n') line++;
                    sb_ch(&sb, src[i++]);
                }
            }
            if (i >= len || src[i] != q) { sb_free(&sb); zerr("line %d: unterminated string", line); }
            i++;
            char *txt = sb_take(&sb);   /* 必须 take：sb.d 未写终止符，直接 strlen 会越界 */
            Tok *ts2 = xmalloc(sizeof(Tok));
            ts2->k = TK_STR; ts2->s = txt; ts2->n = 0; ts2->line = line;
            vec_push(out, ts2);
            continue;
        }

        /* 双字符运算符 */
        if (i + 1 < len) {
            char a = src[i], b = src[i + 1];
            if ((a == '=' && b == '=') || (a == '~' && b == '=') ||
                (a == '<' && b == '=') || (a == '>' && b == '=') ||
                (a == '.' && b == '.')) {
                char buf[3] = { a, b, 0 };
                push_tok(out, TK_SYM, buf, 0, line);
                i += 2;
                continue;
            }
        }
        { char buf[2] = { c, 0 }; push_tok(out, TK_SYM, buf, 0, line); i++; }
    }
    push_tok(out, TK_END, "", 0, line);
}

/* ---------------- 语法器 ---------------- */
typedef struct { Vec *ts; int p; } P;

static Tok *pk(P *s, int o) {
    int i = s->p + o;
    if (i >= s->ts->n) i = s->ts->n - 1;
    return (Tok *)s->ts->d[i];
}
static int p_end(P *s) { return pk(s, 0)->k == TK_END; }

/* 关键：只匹配 SYM / NAME。C++ 版原来只排除 NUM，导致字符串 "-" 被当减号 */
static int is_kw(P *s, const char *w) {
    Tok *t = pk(s, 0);
    if (t->k != TK_SYM && t->k != TK_NAME) return 0;
    return strcmp(t->s, w) == 0;
}
static int m_kw(P *s, const char *w) { if (is_kw(s, w)) { s->p++; return 1; } return 0; }
static void ex_kw(P *s, const char *w) {
    if (!m_kw(s, w)) {
        Tok *t = pk(s, 0);
        zerr("line %d: expect '%s', got '%s'", t->line, w, t->s);
    }
}
static char *p_id(P *s) {
    Tok *t = pk(s, 0);
    if (t->k != TK_NAME) zerr("line %d: expect name", t->line);
    s->p++;
    return t->s;
}

static Node *p_expr(P *s);
static Node *p_or(P *s);
static Node *p_expr_and(P *s);
static Node *p_cmp(P *s);
static Node *p_concat(P *s);
static Node *p_add(P *s);
static Node *p_mul(P *s);
static Node *p_unary(P *s);
static Node *p_pow(P *s);
static Node *p_postfix(P *s);
static Node *p_primary(P *s);
static Node *p_body_until(P *s, Vec *out);
static Node *p_block(P *s);
static Node *p_body(P *s);
static Node *p_stmt(P *s);
static Node *parse_program(P *s);

static Node *bin_node(P *s, const char *op, Node *l, Node *r) {
    (void)s;
    Node *e = nd(N_BIN, l ? l->line : 0);
    e->s = xstrdup(op); e->a = l; e->b = r;
    return e;
}

static Node *p_or(P *s) {
    Node *l = NULL;
    {
        Node *a = NULL;
        /* and 层 */
        a = p_expr_and(s);
        l = a;
    }
    while (m_kw(s, "or")) {
        Node *r = p_expr_and(s);
        l = bin_node(s, "or", l, r);
    }
    return l;
}
static Node *p_expr_and(P *s) {
    Node *l = p_cmp(s);
    while (m_kw(s, "and")) {
        Node *r = p_cmp(s);
        l = bin_node(s, "and", l, r);
    }
    return l;
}
static Node *p_cmp(P *s) {
    Node *l = p_concat(s);
    for (;;) {
        const char *ops[] = { "<", "<=", ">", ">=", "==", "~=", NULL };
        const char *hit = NULL;
        for (int i = 0; ops[i]; i++) if (is_kw(s, ops[i])) { hit = ops[i]; s->p++; break; }
        if (!hit) break;
        Node *r = p_concat(s);
        l = bin_node(s, hit, l, r);
    }
    return l;
}
static Node *p_concat(P *s) {
    Node *l = p_add(s);
    if (m_kw(s, "..")) {
        Node *r = p_concat(s);
        return bin_node(s, "..", l, r);
    }
    return l;
}
static Node *p_add(P *s) {
    Node *l = p_mul(s);
    for (;;) {
        const char *hit = NULL;
        if (is_kw(s, "+")) { hit = "+"; s->p++; }
        else if (is_kw(s, "-")) { hit = "-"; s->p++; }
        if (!hit) break;
        Node *r = p_mul(s);
        l = bin_node(s, hit, l, r);
    }
    return l;
}
static Node *p_mul(P *s) {
    Node *l = p_unary(s);
    for (;;) {
        const char *hit = NULL;
        if (is_kw(s, "*")) { hit = "*"; s->p++; }
        else if (is_kw(s, "/")) { hit = "/"; s->p++; }
        else if (is_kw(s, "%")) { hit = "%"; s->p++; }
        if (!hit) break;
        Node *r = p_unary(s);
        l = bin_node(s, hit, l, r);
    }
    return l;
}
static Node *p_unary(P *s) {
    const char *op = NULL;
    if (m_kw(s, "not")) op = "not";
    else if (is_kw(s, "-")) { op = "-"; s->p++; }
    else if (is_kw(s, "#")) { op = "#"; s->p++; }
    if (op) {
        Node *e = nd(N_UN, 0);
        Node *inner = p_unary(s);
        e->s = xstrdup(op); e->a = inner; e->line = inner ? inner->line : 0;
        return e;
    }
    return p_pow(s);
}
static Node *p_pow(P *s) {
    Node *l = p_postfix(s);
    if (m_kw(s, "^")) {
        Node *r = p_unary(s);
        return bin_node(s, "^", l, r);
    }
    return l;
}
static Node *p_primary(P *s);
static Node *p_postfix(P *s) {
    Node *e = p_primary(s);
    for (;;) {
        if (m_kw(s, ".")) {
            char *name = p_id(s);
            Node *ix = nd(N_INDEX, e->line);
            Node *k = nd(N_STR, e->line); k->s = name;
            ix->a = e; ix->b = k;
            e = ix;
        } else if (m_kw(s, "[")) {
            Node *k = p_expr(s);
            ex_kw(s, "]");
            Node *ix = nd(N_INDEX, e->line);
            ix->a = e; ix->b = k;
            e = ix;
        } else if (is_kw(s, ":") && pk(s, 1)->k == TK_NAME) {
            /* 只有 a:name( 形式才当方法调用，避免和三元/标签混淆 */
            s->p++;
            char *name = p_id(s);
            ex_kw(s, "(");
            Node *c = nd(N_CALL, e->line);
            c->a = e; c->s = name;
            if (!is_kw(s, ")")) {
                do { vec_push(&c->kids, p_expr(s)); } while (m_kw(s, ","));
            }
            ex_kw(s, ")");
            e = c;
        } else if (m_kw(s, "(")) {
            Node *c = nd(N_CALL, e->line);
            c->a = e; c->s = xstrdup("");
            if (!is_kw(s, ")")) {
                do { vec_push(&c->kids, p_expr(s)); } while (m_kw(s, ","));
            }
            ex_kw(s, ")");
            e = c;
        } else break;
    }
    return e;
}
static Node *p_primary(P *s) {
    Tok *t = pk(s, 0);

    if (t->k == TK_NUM) { s->p++; Node *e = nd(N_NUM, t->line); e->num = t->n; return e; }
    if (t->k == TK_STR) { s->p++; Node *e = nd(N_STR, t->line); e->s = xstrdup(t->s); return e; }
    if (m_kw(s, "nil")) { return nd(N_NIL, pk(s, 0)->line); }
    if (m_kw(s, "true")) { Node *e = nd(N_BOOL, 0); e->num = 1; return e; }
    if (m_kw(s, "false")) { Node *e = nd(N_BOOL, 0); e->num = 0; return e; }

    if (m_kw(s, "function")) {
        ex_kw(s, "(");
        Node *fn = nd(N_FUNC, 0);
        if (!is_kw(s, ")")) {
            do { vec_push(&fn->names, xstrdup(p_id(s))); } while (m_kw(s, ","));
        }
        ex_kw(s, ")");
        fn->a = p_body(s);
        return fn;
    }

    if (t->k == TK_NAME) {
        s->p++;
        Node *e = nd(N_VAR, t->line);
        e->s = xstrdup(t->s);
        return e;
    }

    if (m_kw(s, "(")) { Node *e = p_expr(s); ex_kw(s, ")"); return e; }

    if (m_kw(s, "{")) {
        Node *tab = nd(N_TABLE, t->line);
        while (!is_kw(s, "}") && !p_end(s)) {
            Node *key = NULL, *val = NULL;
            if (m_kw(s, "[")) {
                key = p_expr(s);
                ex_kw(s, "]");
                ex_kw(s, "=");
                val = p_expr(s);
            } else if (pk(s, 0)->k == TK_NAME && pk(s, 1)->k == TK_SYM &&
                       strcmp(pk(s, 1)->s, "=") == 0) {
                char *name = p_id(s);
                s->p++;   /* '=' */
                key = nd(N_STR, 0); key->s = name;
                val = p_expr(s);
            } else {
                val = p_expr(s);
                key = nd(N_NUM, 0);
                key->num = (double)(tab->kids.n + 1);
            }
            Node *f = nd(N_FIELD, 0);
            f->a = key; f->b = val;
            vec_push(&tab->kids, f);
            if (!m_kw(s, ",") && !m_kw(s, ";")) break;
        }
        ex_kw(s, "}");
        return tab;
    }

    zerr("line %d: unexpected token '%s'", t->line, t->s);
    return NULL;
}

/* function / if-then 的块体不写 do */
static Node *p_body_until(P *s, Vec *out) {
    Node *b = nd(S_BLOCK, 0);
    while (!p_end(s)) {
        int stop = 0;
        for (int i = 0; i < out->n; i++) if (is_kw(s, (char *)out->d[i])) { stop = 1; break; }
        if (stop) break;
        vec_push(&b->kids, p_stmt(s));
    }
    return b;
}
static Node *p_body(P *s) {
    Vec terms; vec_init(&terms);
    vec_push(&terms, "end");
    Node *b = p_body_until(s, &terms);
    vec_free(&terms);
    ex_kw(s, "end");
    return b;
}
/* while / for / do 需要 do */
static Node *p_block(P *s) {
    ex_kw(s, "do");
    Node *b = nd(S_BLOCK, 0);
    while (!is_kw(s, "end") && !p_end(s)) vec_push(&b->kids, p_stmt(s));
    ex_kw(s, "end");
    return b;
}

static Node *p_stmt(P *s) {
    int line = pk(s, 0)->line;

    /* ---- import / export ---- */
    if (m_kw(s, "import")) {
        if (pk(s, 0)->k != TK_STR) zerr("line %d: import 后面需要字符串路径", pk(s, 0)->line);
        Tok *t = (Tok *)s->ts->d[s->p++];
        Node *n = nd(S_IMPORT, line);
        n->s = xstrdup(t->s);
        if (m_kw(s, "as")) n->s2 = xstrdup(p_id(s));
        m_kw(s, ";");
        return n;
    }
    if (m_kw(s, "export")) {
        Node *inner = p_stmt(s);
        Node *n = nd(S_EXPORT, line);
        n->a = inner;
        if (inner->t == S_LOCAL) n->s = xstrdup(inner->s);
        else if (inner->t == S_ASSIGN && inner->a && inner->a->t == N_VAR) n->s = xstrdup(inner->a->s);
        return n;
    }

    if (m_kw(s, "local")) {
        if (m_kw(s, "function")) {
            Node *fn = nd(N_FUNC, line);
            fn->s = xstrdup(p_id(s));
            ex_kw(s, "(");
            if (!is_kw(s, ")")) { do { vec_push(&fn->names, xstrdup(p_id(s))); } while (m_kw(s, ",")); }
            ex_kw(s, ")");
            fn->a = p_body(s);
            Node *st = nd(S_LOCAL, line);
            st->s = xstrdup(fn->s);
            st->a = fn;
            return st;
        }
        Node *st = nd(S_LOCAL, line);
        st->s = xstrdup(p_id(s));
        if (m_kw(s, "=")) st->a = p_expr(s);
        else st->a = nd(N_NIL, line);
        return st;
    }

    if (m_kw(s, "function")) {
        char *base = p_id(s);
        Node *target = nd(N_VAR, line);
        target->s = base;
        int method = 0;
        for (;;) {
            if (m_kw(s, ".")) {
                Node *ix = nd(N_INDEX, line);
                Node *k = nd(N_STR, line); k->s = xstrdup(p_id(s));
                ix->a = target; ix->b = k; target = ix;
            } else if (m_kw(s, ":")) {
                Node *ix = nd(N_INDEX, line);
                Node *k = nd(N_STR, line); k->s = xstrdup(p_id(s));
                ix->a = target; ix->b = k; target = ix;
                method = 1;
                break;
            } else break;
        }
        Node *fn = nd(N_FUNC, line);
        ex_kw(s, "(");
        if (method) vec_push(&fn->names, xstrdup("self"));
        if (!is_kw(s, ")")) { do { vec_push(&fn->names, xstrdup(p_id(s))); } while (m_kw(s, ",")); }
        ex_kw(s, ")");
        fn->a = p_body(s);
        Node *st = nd(S_ASSIGN, line);
        st->a = target; st->b = fn;
        return st;
    }

    if (m_kw(s, "if")) {
        Node *cond = p_expr(s);
        ex_kw(s, "then");
        Vec t1; vec_init(&t1); vec_push(&t1, "end"); vec_push(&t1, "else"); vec_push(&t1, "elseif");
        Node *then_b = p_body_until(s, &t1);
        vec_free(&t1);

        Vec branches; vec_init(&branches);   /* 每项是 Node*(IfS) */
        while (m_kw(s, "elseif")) {
            Node *c2 = p_expr(s);
            ex_kw(s, "then");
            Vec t2; vec_init(&t2); vec_push(&t2, "end"); vec_push(&t2, "else"); vec_push(&t2, "elseif");
            Node *b2 = p_body_until(s, &t2);
            vec_free(&t2);
            Node *i2 = nd(S_IF, line);
            i2->a = c2; i2->b = b2;
            vec_push(&branches, i2);
        }
        Node *else_b = NULL;
        if (m_kw(s, "else")) {
            Vec t3; vec_init(&t3); vec_push(&t3, "end");
            else_b = p_body_until(s, &t3);
            vec_free(&t3);
        }
        ex_kw(s, "end");

        /* elseif 链从后往前挂 */
        for (int i = branches.n - 1; i >= 0; i--) {
            Node *b = (Node *)branches.d[i];
            b->c = else_b;
            else_b = b;
        }
        vec_free(&branches);

        Node *st = nd(S_IF, line);
        st->a = cond; st->b = then_b; st->c = else_b;
        return st;
    }

    if (m_kw(s, "while")) {
        Node *st = nd(S_WHILE, line);
        st->a = p_expr(s);
        st->b = p_block(s);
        return st;
    }

    if (m_kw(s, "for")) {
        Node *st = nd(S_FOR, line);
        st->s = xstrdup(p_id(s));
        ex_kw(s, "=");
        st->a = p_expr(s);
        ex_kw(s, ",");
        st->b = p_expr(s);
        if (m_kw(s, ",")) st->c = p_expr(s);
        else { st->c = nd(N_NUM, line); st->c->num = 1.0; }
        st->kids = p_block(s)->kids;
        return st;
    }

    if (m_kw(s, "return")) {
        Node *st = nd(S_RETURN, line);
        if (!is_kw(s, "end") && !is_kw(s, ";") && !is_kw(s, "}")) st->a = p_expr(s);
        m_kw(s, ";");
        return st;
    }
    if (m_kw(s, "break")) { m_kw(s, ";"); return nd(S_BREAK, line); }
    if (m_kw(s, "do")) {
        Node *st = nd(S_DO, line);
        st->a = p_block(s);
        return st;
    }

    Node *e = p_expr(s);
    if (m_kw(s, "=")) {
        Node *v = p_expr(s);
        Node *st = nd(S_ASSIGN, line);
        st->a = e; st->b = v;
        return st;
    }
    m_kw(s, ";");
    Node *st = nd(S_EXPR, line);
    st->a = e;
    return st;
}

static Node *p_expr(P *s) { return p_or(s); }

static Node *parse_program(P *s) {
    Node *prog = nd(S_BLOCK, 1);
    while (!p_end(s)) vec_push(&prog->kids, p_stmt(s));
    return prog;
}
/* ============================================================
 * 第三部分：对象系统 + 解释器
 *
 * 与 C++ 版的对应关系：
 *   shared_ptr<Value>/<Tensor>  ->  rc 引用计数（约定：返回 Value* 的函数交出一个新引用）
 *   throw runtime_error         ->  zerr() + setjmp/longjmp 守卫栈
 *   ReturnSig / BreakSig        ->  g_sig 信号（执行链每层检查后向上传播）
 *   dynamic_pointer_cast        ->  Node.t / Value.t 标签分派
 * ============================================================ */
typedef enum { V_NIL, V_BOOL, V_NUM, V_STR, V_TAB, V_FUNC, V_TEN } VT;

struct Value;
typedef struct Table { int rc; Vec arr; HM hash; } Table;
typedef struct Env { int rc; HM vars; struct Env *parent; } Env;
typedef struct Value Value;
typedef Value *(*NativeFn)(Value **args, int nargs);
typedef struct Closure {
    int rc;
    Vec params;       /* char* 形参名 */
    Node *body;
    Env *env;
    NativeFn native;  /* 非空 = 内建函数 */
} Closure;

struct Value {
    int rc;
    VT t;
    int b;
    double n;
    char *s;
    Table *tab;
    Closure *fn;
    Tensor *ten;
};

/* 全局单例：NIL 不参与释放 */
static Value g_nil = { 0x40000000, V_NIL, 0, 0.0, NULL, NULL, NULL, NULL };
static Value *v_nil(void) { return &g_nil; }

static void v_unref(Value *v);
static Value *v_ref(Value *v) { if (v && v != &g_nil) v->rc++; return v; }

static Value *v_num(double n) { Value *v = xmalloc(sizeof(Value)); memset(v, 0, sizeof(Value)); v->rc = 1; v->t = V_NUM; v->n = n; return v; }
static Value *v_bool(int b) { Value *v = xmalloc(sizeof(Value)); memset(v, 0, sizeof(Value)); v->rc = 1; v->t = V_BOOL; v->b = b ? 1 : 0; return v; }
static Value *v_str_take(char *s) { Value *v = xmalloc(sizeof(Value)); memset(v, 0, sizeof(Value)); v->rc = 1; v->t = V_STR; v->s = s ? s : xstrdup(""); return v; }
static Value *v_str(const char *s) { return v_str_take(xstrdup(s ? s : "")); }
static Value *v_tab(Table *t) { Value *v = xmalloc(sizeof(Value)); memset(v, 0, sizeof(Value)); v->rc = 1; v->t = V_TAB; v->tab = t; return v; }
static Value *v_func(Closure *c) { Value *v = xmalloc(sizeof(Value)); memset(v, 0, sizeof(Value)); v->rc = 1; v->t = V_FUNC; v->fn = c; return v; }
static Value *v_ten(Tensor *t) { Value *v = xmalloc(sizeof(Value)); memset(v, 0, sizeof(Value)); v->rc = 1; v->t = V_TEN; v->ten = t; return v; }

static Table *tab_new(void) { Table *t = xmalloc(sizeof(Table)); t->rc = 1; vec_init(&t->arr); hm_init(&t->hash, 16); return t; }
static Table *tab_ref(Table *t) { if (t) t->rc++; return t; }

static void free_val(void *p) { v_unref((Value *)p); }

static void tab_unref(Table *t) {
    if (!t || --t->rc > 0) return;
    for (int i = 0; i < t->arr.n; i++) v_unref((Value *)t->arr.d[i]);
    vec_free(&t->arr);
    hm_free(&t->hash, free_val);
    free(t);
}
static void tab_set_s(Table *t, const char *k, Value *v) {
    void *old = hm_put(&t->hash, k, v_ref(v));
    if (old) v_unref((Value *)old);
}
static Value *tab_get_s(Table *t, const char *k) {
    void *p = hm_get(&t->hash, k);
    return p ? (Value *)p : NULL;
}

static void v_unref(Value *v) {
    if (!v || v == &g_nil || --v->rc > 0) return;
    switch (v->t) {
    case V_STR: free(v->s); break;
    case V_TAB: tab_unref(v->tab); break;
    case V_TEN: t_unref(v->ten); break;
    case V_FUNC: {
        Closure *c = v->fn;
        if (c && --c->rc == 0) {
            for (int i = 0; i < c->params.n; i++) free(c->params.d[i]);
            vec_free(&c->params);
            if (c->env) c->env->rc--;
            free(c);
        }
        break;
    }
    default: break;
    }
    free(v);
}

/* ---------------- Env ---------------- */
static Env *env_new(Env *parent) {
    Env *e = xmalloc(sizeof(Env));
    e->rc = 1;
    hm_init(&e->vars, 16);
    e->parent = parent;
    if (parent) parent->rc++;
    return e;
}
static void env_unref(Env *e) {
    if (!e || --e->rc > 0) return;
    hm_free(&e->vars, free_val);
    if (e->parent) e->parent->rc--;
    free(e);
}
static Value *env_get(Env *e, const char *k) {
    while (e) {
        void *p = hm_get(&e->vars, k);
        if (p) return v_ref((Value *)p);
        e = e->parent;
    }
    return v_nil();
}
static void env_define(Env *e, const char *k, Value *v) {
    void *old = hm_put(&e->vars, k, v_ref(v));
    if (old) v_unref((Value *)old);
}
static void env_assign(Env *e, const char *k, Value *v) {
    for (Env *p = e; p; p = p->parent) {
        if (hm_has(&p->vars, k)) {
            void *old = hm_put(&p->vars, k, v_ref(v));
            if (old) v_unref((Value *)old);
            return;
        }
    }
    env_define(e, k, v);
}

/* ---------------- 工具 ---------------- */
static int truthy(Value *v) {
    if (!v || v->t == V_NIL) return 0;
    if (v->t == V_BOOL) return v->b;
    return 1;
}
static char *tostr(Value *v) {
    if (!v || v->t == V_NIL) return xstrdup("nil");
    if (v->t == V_BOOL) return xstrdup(v->b ? "true" : "false");
    if (v->t == V_NUM) return xfmt("%g", v->n);
    if (v->t == V_STR) return xstrdup(v->s);
    if (v->t == V_TAB) return xstrdup("table");
    if (v->t == V_FUNC) return xstrdup("function");
    if (v->t == V_TEN) return xstrdup("tensor");
    return xstrdup("?");
}
static double numv(Value *v) {
    if (!v) zerr("number expected, got nil");
    if (v->t == V_NUM) return v->n;
    if (v->t == V_TEN) return t_sv(v->ten);
    if (v->t == V_BOOL) return v->b ? 1 : 0;
    if (v->t == V_STR) return atof(v->s);
    { char *s = tostr(v); zerr("number expected, got %s", s); }
    return 0;
}
static Tensor *tenv(Value *v) {
    if (!v || v->t != V_TEN) {
        char *s = v ? tostr(v) : xstrdup("nil");
        zerr("tensor expected, got %s", s);
    }
    return v->ten;
}

/* ---------------- 前向声明 ---------------- */
static Value *eval_node(Node *e, Env *env);
static void exec_stmt(Node *s, Env *env);
static Value *call_value(Value *callee, Value **args, int nargs); /* 消耗 args 的引用 */
static Value *get_index(Value *obj, Value *key);
static void set_index(Value *obj, Value *key, Value *val);
static Table *load_module(const char *spec);
static Value *str_method_call(const char *name, Value *obj, Value **args, int n);

/* 解释器全局状态 */
static Env *g_root;
static Env *g_top_env;
static char *g_current_file;

/* return / break 信号（替代 C++ 异常） */
static int g_sig;
static Value *g_ret;

/* ---------------- 张量方法 ---------------- */
static Value *tensor_method(Tensor *t, const char *name) {
    size_t sz = (size_t)t->r * t->c;
    if (!strcmp(name, "item")) return v_num(t_sv(t));
    if (!strcmp(name, "shape")) {
        Table *tb = tab_new();
        vec_push(&tb->arr, v_num(t->r));
        vec_push(&tb->arr, v_num(t->c));
        return v_tab(tb);
    }
    if (!strcmp(name, "numel")) return v_num((double)sz);
    if (!strcmp(name, "max")) {
        double mx = -1e300;
        for (size_t i = 0; i < sz; i++) if (t->d[i] > mx) mx = t->d[i];
        return v_num(sz ? mx : -1e300);
    }
    if (!strcmp(name, "min")) {
        double mn = 1e300;
        for (size_t i = 0; i < sz; i++) if (t->d[i] < mn) mn = t->d[i];
        return v_num(sz ? mn : 1e300);
    }
    if (!strcmp(name, "mean")) {
        double s = 0;
        for (size_t i = 0; i < sz; i++) s += t->d[i];
        return v_num(sz ? s / (double)sz : 0.0);
    }
    if (!strcmp(name, "backward")) { backward(t); return v_nil(); }
    if (!strcmp(name, "zero_grad")) { zero_grad(t); return v_nil(); }
    if (!strcmp(name, "t")) return v_ten(t_transpose(t));
    if (!strcmp(name, "relu")) return v_ten(t_relu(t));
    if (!strcmp(name, "sigmoid")) return v_ten(t_sigmoid(t));
    if (!strcmp(name, "softmax")) return v_ten(t_softmax(t));
    zerr("unknown tensor method: %s", name);
    return NULL;
}

/* ---------------- 索引 ---------------- */
static Value *get_index(Value *obj, Value *key) {
    if (!obj || obj->t == V_NIL) zerr("index nil");
    if (obj->t == V_TEN) {
        int i = (int)numv(key);
        size_t sz = (size_t)obj->ten->r * obj->ten->c;
        if (i >= 1 && (size_t)i <= sz) return v_num(obj->ten->d[i - 1]);
        return v_nil();
    }
    if (obj->t == V_STR) {
        int i = (int)numv(key);
        int len = (int)strlen(obj->s);
        if (i >= 1 && i <= len) { char buf[2]; buf[0] = obj->s[i - 1]; buf[1] = 0; return v_str(buf); }
        return v_nil();
    }
    if (obj->t == V_TAB) {
        if (key->t == V_NUM) {
            int i = (int)key->n;
            if (i >= 1 && i <= obj->tab->arr.n) return v_ref((Value *)obj->tab->arr.d[i - 1]);
            return v_nil();
        }
        if (key->t == V_STR) {
            void *p = hm_get(&obj->tab->hash, key->s);
            return p ? v_ref((Value *)p) : v_nil();
        }
    }
    zerr("index on non-table");
    return NULL;
}
static void set_index(Value *obj, Value *key, Value *val) {
    if (!obj || obj->t != V_TAB) zerr("set index on non-table");
    if (key->t == V_NUM) {
        int i = (int)key->n;
        while (obj->tab->arr.n < i) vec_push(&obj->tab->arr, v_nil());
        if (i >= 1) {
            Value *old = (Value *)obj->tab->arr.d[i - 1];
            obj->tab->arr.d[i - 1] = v_ref(val);
            v_unref(old);
        }
        return;
    }
    if (key->t == V_STR) { tab_set_s(obj->tab, key->s, val); return; }
    zerr("unsupported table key");
}

/* ---------------- 调用 ---------------- */
static void exec_block(Node *b, Env *env);

static Value *call_value(Value *callee, Value **args, int nargs) {
    if (!callee || callee->t != V_FUNC) {
        for (int i = 0; i < nargs; i++) v_unref(args[i]);
        zerr("not callable");
    }
    Closure *c = callee->fn;
    if (c->native) {
        Value *r = c->native(args, nargs);
        for (int i = 0; i < nargs; i++) v_unref(args[i]);
        return r;
    }
    Env *local = env_new(c->env);
    for (int i = 0; i < c->params.n; i++) {
        Value *v = (i < nargs) ? args[i] : v_nil();
        env_define(local, (char *)c->params.d[i], v);
    }
    for (int i = 0; i < nargs; i++) v_unref(args[i]);

    Value *result = NULL;
    Guard g;
    if (GUARD_TRY(g) == 0) {
        exec_block(c->body, local);
        if (g_sig == 1) { result = g_ret ? g_ret : v_nil(); g_ret = NULL; g_sig = 0; }
        else result = v_nil();
        guard_pop(&g);
    } else {
        guard_pop(&g);
        g_sig = 0;
        if (g_ret) { v_unref(g_ret); g_ret = NULL; }
        env_unref(local);
        zreerr();
    }
    env_unref(local);
    return result;
}

/* ---------------- 表达式 ---------------- */
static Value *eval_node(Node *e, Env *env) {
    switch (e->t) {
    case N_NIL: return v_nil();
    case N_BOOL: return v_bool((int)e->num);
    case N_NUM: return v_num(e->num);
    case N_STR: return v_str(e->s);
    case N_VAR: return env_get(env, e->s);

    case N_TABLE: {
        Table *tb = tab_new();
        for (int i = 0; i < e->kids.n; i++) {
            Node *f = (Node *)e->kids.d[i];
            Value *k = eval_node(f->a, env);
            Value *v = eval_node(f->b, env);
            if (k->t == V_NUM) {
                int idx = (int)k->n;
                while (tb->arr.n < idx) vec_push(&tb->arr, v_nil());
                if (idx >= 1) {
                    Value *old = (Value *)tb->arr.d[idx - 1];
                    tb->arr.d[idx - 1] = v_ref(v);
                    v_unref(old);
                }
            } else if (k->t == V_STR) {
                tab_set_s(tb, k->s, v);
            }
            v_unref(k); v_unref(v);
        }
        return v_tab(tb);
    }

    case N_FUNC: {
        Closure *c = xmalloc(sizeof(Closure));
        memset(c, 0, sizeof(Closure));
        c->rc = 1;
        vec_init(&c->params);
        for (int i = 0; i < e->names.n; i++) vec_push(&c->params, xstrdup((char *)e->names.d[i]));
        c->body = e->a;
        c->env = env;
        env->rc++;
        return v_func(c);
    }

    case N_UN: {
        Value *v = eval_node(e->a, env);
        Value *out = NULL;
        if (!strcmp(e->s, "not")) { out = v_bool(!truthy(v)); }
        else if (!strcmp(e->s, "-")) {
            if (v->t == V_TEN) out = v_ten(t_neg(v->ten));
            else out = v_num(-numv(v));
        } else if (!strcmp(e->s, "#")) {
            int r = 0;
            if (v->t == V_TAB) r = v->tab->arr.n;
            else if (v->t == V_STR) r = (int)strlen(v->s);
            else if (v->t == V_TEN) r = v->ten->r * v->ten->c;
            else { v_unref(v); zerr("length on unsupported type"); }
            out = v_num(r);
        } else { v_unref(v); zerr("unknown unary op: %s", e->s); }
        v_unref(v);
        return out;
    }

    case N_BIN: {
        const char *op = e->s;
        if (!strcmp(op, "and")) {
            Value *l = eval_node(e->a, env);
            if (!truthy(l)) return l;
            v_unref(l);
            return eval_node(e->b, env);
        }
        if (!strcmp(op, "or")) {
            Value *l = eval_node(e->a, env);
            if (truthy(l)) return l;
            v_unref(l);
            return eval_node(e->b, env);
        }
        Value *l = eval_node(e->a, env);
        Value *r = eval_node(e->b, env);
        Value *out = NULL;

        if (l->t == V_TEN || r->t == V_TEN) {
            Tensor *a = (l->t == V_TEN) ? t_ref(l->ten) : t_scalar(numv(l));
            Tensor *b = (r->t == V_TEN) ? t_ref(r->ten) : t_scalar(numv(r));
            int eop = -1;
            if (!strcmp(op, "+")) eop = OP_ADD;
            else if (!strcmp(op, "-")) eop = OP_SUB;
            else if (!strcmp(op, "*")) eop = OP_MUL;
            else if (!strcmp(op, "/")) eop = OP_DIV;
            if (eop < 0) { t_unref(a); t_unref(b); v_unref(l); v_unref(r); zerr("unsupported tensor op: %s", op); }
            out = v_ten(t_elem(a, b, eop));
            t_unref(a); t_unref(b);
        } else if (!strcmp(op, "..")) {
            char *sl = tostr(l), *sr = tostr(r);
            out = v_str_take(xfmt("%s%s", sl, sr));
            free(sl); free(sr);
        } else if (!strcmp(op, "+")) out = v_num(numv(l) + numv(r));
        else if (!strcmp(op, "-")) out = v_num(numv(l) - numv(r));
        else if (!strcmp(op, "*")) out = v_num(numv(l) * numv(r));
        else if (!strcmp(op, "/")) out = v_num(numv(l) / numv(r));
        else if (!strcmp(op, "%")) { double a = numv(l), b = numv(r); out = v_num(a - floor(a / b) * b); }
        else if (!strcmp(op, "^")) out = v_num(pow(numv(l), numv(r)));
        else if (!strcmp(op, "==") || !strcmp(op, "~=")) {
            int eq = 0;
            if (l->t == r->t) {
                if (l->t == V_NUM) eq = (l->n == r->n);
                else if (l->t == V_BOOL) eq = (l->b == r->b);
                else if (l->t == V_STR) eq = (strcmp(l->s, r->s) == 0);
                else if (l->t == V_NIL) eq = 1;
                else eq = (l == r);
            }
            /* 注意："==" 和 "~=" 的第二个字符都是 '='，必须看首字符判定 */
            out = v_bool((op[0] == '=') ? eq : !eq);
        } else if (l->t == V_STR && r->t == V_STR) {
            int cmp = strcmp(l->s, r->s);
            if (!strcmp(op, "<")) out = v_bool(cmp < 0);
            else if (!strcmp(op, "<=")) out = v_bool(cmp <= 0);
            else if (!strcmp(op, ">")) out = v_bool(cmp > 0);
            else if (!strcmp(op, ">=")) out = v_bool(cmp >= 0);
        }
        if (!out) {
            double a = numv(l), bb = numv(r);
            if (!strcmp(op, "<")) out = v_bool(a < bb);
            else if (!strcmp(op, "<=")) out = v_bool(a <= bb);
            else if (!strcmp(op, ">")) out = v_bool(a > bb);
            else if (!strcmp(op, ">=")) out = v_bool(a >= bb);
        }
        v_unref(l); v_unref(r);
        if (!out) zerr("unknown binary op: %s", op);
        return out;
    }

    case N_INDEX: {
        Value *o = eval_node(e->a, env);
        Value *k = eval_node(e->b, env);
        Value *r = get_index(o, k);
        v_unref(o); v_unref(k);
        return r;
    }

    case N_CALL: {
        int n = e->kids.n;
        Value **args = n ? xmalloc(sizeof(Value *) * (size_t)n) : NULL;
        for (int i = 0; i < n; i++) args[i] = eval_node((Node *)e->kids.d[i], env);

        if (e->s && *e->s) {   /* obj:method(...) */
            Value *obj = eval_node(e->a, env);
            Value *out = NULL;
            if (obj->t == V_TEN) {
                for (int i = 0; i < n; i++) v_unref(args[i]);
                out = tensor_method(obj->ten, e->s);
            } else if (obj->t == V_STR) {
                out = str_method_call(e->s, obj, args, n);
            } else if (obj->t == V_TAB) {
                Value *fn = tab_get_s(obj->tab, e->s);
                if (!fn) {
                    v_unref(obj);
                    for (int i = 0; i < n; i++) v_unref(args[i]);
                    free(args);
                    zerr("method not found: %s", e->s);
                }
                Value **fa = xmalloc(sizeof(Value *) * (size_t)(n + 1));
                fa[0] = v_ref(obj);
                for (int i = 0; i < n; i++) fa[i + 1] = args[i];
                out = call_value(fn, fa, n + 1);
                free(fa);
            } else {
                for (int i = 0; i < n; i++) v_unref(args[i]);
                v_unref(obj);
                free(args);
                zerr("method call on non-table/tensor");
            }
            v_unref(obj);
            free(args);
            return out;
        }
        Value *callee = eval_node(e->a, env);
        Value *out = call_value(callee, args, n);
        v_unref(callee);
        free(args);
        return out;
    }

    default:
        zerr("unknown expr node %d", (int)e->t);
        return NULL;
    }
}

/* string 方法语法糖：s:sub(1,2) -> string.sub(s,1,2) */
extern Value *string_dispatch(const char *name, Value **args, int nargs);
static Value *str_method_call(const char *name, Value *obj, Value **args, int n) {
    Value **fa = xmalloc(sizeof(Value *) * (size_t)(n + 1));
    fa[0] = v_ref(obj);
    for (int i = 0; i < n; i++) fa[i + 1] = args[i];
    Value *r = string_dispatch(name, fa, n + 1);
    for (int i = 0; i < n + 1; i++) v_unref(fa[i]);   /* string_dispatch 不消耗引用，这里统一归还 */
    free(fa);
    return r;
}

/* ---------------- 语句 ---------------- */
static void exec_block(Node *b, Env *env) {
    for (int i = 0; i < b->kids.n; i++) {
        exec_stmt((Node *)b->kids.d[i], env);
        if (g_sig) return;
    }
}
static void exec_stmt(Node *s, Env *env) {
    switch (s->t) {
    case S_LOCAL: {
        Value *v = eval_node(s->a, env);
        env_define(env, s->s, v);
        v_unref(v);
        return;
    }
    case S_ASSIGN: {
        Value *v = eval_node(s->b, env);
        if (s->a->t == N_VAR) env_assign(env, s->a->s, v);
        else if (s->a->t == N_INDEX) {
            Value *o = eval_node(s->a->a, env);
            Value *k = eval_node(s->a->b, env);
            set_index(o, k, v);
            v_unref(o); v_unref(k);
        } else zerr("invalid assignment target");
        v_unref(v);
        return;
    }
    case S_EXPR: { Value *v = eval_node(s->a, env); v_unref(v); return; }
    case S_BLOCK: {
        Env *child = env_new(env);
        exec_block(s, child);
        env_unref(child);
        return;
    }
    case S_IF: {
        Value *c = eval_node(s->a, env);
        int t = truthy(c);
        v_unref(c);
        if (t) exec_stmt(s->b, env);
        else if (s->c) exec_stmt(s->c, env);
        return;
    }
    case S_WHILE: {
        for (;;) {
            Value *c = eval_node(s->a, env);
            int t = truthy(c);
            v_unref(c);
            if (!t) break;
            exec_stmt(s->b, env);
            if (g_sig == 2) { g_sig = 0; break; }
            if (g_sig) break;
        }
        return;
    }
    case S_FOR: {
        double a = numv(eval_node(s->a, env));
        double bb = numv(eval_node(s->b, env));
        double st = numv(eval_node(s->c, env));
        if (st == 0) zerr("for step 0");
        for (double i = a; (st > 0 ? i <= bb : i >= bb); i += st) {
            Env *loop = env_new(env);
            env_define(loop, s->s, v_num(i));
            int bail = 0;
            for (int q = 0; q < s->kids.n; q++) {
                exec_stmt((Node *)s->kids.d[q], loop);
                if (g_sig == 2) { g_sig = 0; bail = 2; break; }
                if (g_sig) { bail = 1; break; }
            }
            env_unref(loop);
            if (bail) return;
        }
        return;
    }
    case S_RETURN: {
        if (g_sig == 1 && g_ret) v_unref(g_ret);
        g_ret = s->a ? eval_node(s->a, env) : v_nil();
        g_sig = 1;
        return;
    }
    case S_BREAK: g_sig = 2; return;
    case S_DO: exec_stmt(s->a, env); return;

    case S_IMPORT: {
        Table *ex = load_module(s->s);
        Env *target = g_top_env ? g_top_env : env;
        if (!s->s2 || !*s->s2) {
            /* 并入顶层作用域 */
            for (int bi = 0; bi < ex->hash.nb; bi++)
                for (HME *it = ex->hash.b[bi]; it; it = it->next)
                    env_define(target, it->key, (Value *)it->val);
        } else {
            env_define(target, s->s2, v_tab(ex));
        }
        tab_unref(ex);
        return;
    }
    case S_EXPORT: exec_stmt(s->a, env); return;

    default: zerr("unknown stmt node %d", (int)s->t);
    }
}
/* ============================================================
 * 第四部分：内建函数
 * 内建约定：args 的引用由调用方持有并释放；返回值必须是新引用
 * ============================================================ */
static Vec g_argv;

static Value *mk_native(NativeFn f) {
    Closure *c = xmalloc(sizeof(Closure));
    memset(c, 0, sizeof(Closure));
    c->rc = 1;
    vec_init(&c->params);
    c->native = f;
    return v_func(c);
}
static void def_g(const char *name, NativeFn f) {
    Value *v = mk_native(f);
    env_define(g_root, name, v);
    v_unref(v);
}
static void def_t(Table *t, const char *name, NativeFn f) {
    Value *v = mk_native(f);
    tab_set_s(t, name, v);
    v_unref(v);
}

/* ---------------- 基础 ---------------- */
static Value *b_print(Value **a, int n) {
    (void)a;
    for (int i = 0; i < n; i++) {
        if (i) putchar('\t');
        Value *v = a[i];
        if (v->t == V_TEN) {
            Tensor *t = v->ten;
            printf("Tensor(%dx%d)\n", t->r, t->c);
            for (int r = 0; r < t->r; r++) {
                for (int c = 0; c < t->c; c++) printf("%9.4f", t->d[(size_t)r * t->c + c]);
                putchar('\n');
            }
        } else {
            char *s = tostr(v);
            fputs(s, stdout);
            free(s);
        }
    }
    putchar('\n');
    fflush(stdout);
    return v_nil();
}
static Value *b_tostring(Value **a, int n) { (void)n; return v_str_take(a[0] ? tostr(a[0]) : xstrdup("")); }
static Value *b_tonumber(Value **a, int n) {
    if (!n) return v_nil();
    Value *v = a[0];
    if (v->t == V_NUM) return v_num(v->n);
    if (v->t == V_BOOL) return v_num(v->b ? 1 : 0);
    if (v->t == V_TEN) return v_num(t_sv(v->ten));
    if (v->t == V_STR) {
        const char *s = v->s;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s) return v_nil();
        char *end = NULL;
        double d = strtod(s, &end);
        if (end == s) return v_nil();
        return v_num(d);
    }
    return v_nil();
}
static Value *b_assert(Value **a, int n) {
    if (!n || !truthy(a[0])) {
        if (n > 1) { char *s = tostr(a[1]); zerr("%s", s); }
        zerr("assert failed");
    }
    return v_nil();
}
static Value *b_error(Value **a, int n) {
    char *s = n ? tostr(a[0]) : xstrdup("error");
    zerr("%s", s);
    return NULL;
}
static Value *b_pcall(Value **a, int n) {
    Table *tb = tab_new();
    if (n < 1 || a[0]->t != V_FUNC) {
        vec_push(&tb->arr, v_bool(0));
        vec_push(&tb->arr, v_str("pcall: function expected"));
        return v_tab(tb);
    }
    Value **args = n > 1 ? xmalloc(sizeof(Value *) * (size_t)(n - 1)) : NULL;
    for (int i = 1; i < n; i++) args[i - 1] = v_ref(a[i]);

    Guard g;
    if (GUARD_TRY(g) == 0) {
        Value *callee = v_ref(a[0]);
        Value *r = call_value(callee, args, n - 1);
        v_unref(callee);
        vec_push(&tb->arr, v_bool(1));
        vec_push(&tb->arr, r);
        guard_pop(&g);
    } else {
        guard_pop(&g);
        g_sig = 0;
        if (g_ret) { v_unref(g_ret); g_ret = NULL; }
        /* args 元素已由 call_value 的错误分支释放，这里只释放数组本身 */
        free(args);
        vec_push(&tb->arr, v_bool(0));
        vec_push(&tb->arr, v_str(g_err));
        return v_tab(tb);
    }
    free(args);
    return v_tab(tb);
}
static Value *b_set_threads(Value **a, int n) {
    int t = n ? (int)numv(a[0]) : 1;
    if (t < 1) t = 1;
    g_threads = t;
    return v_num(get_threads());
}
static Value *b_get_threads(Value **a, int n) { (void)a; (void)n; return v_num(get_threads()); }

/* ---------------- tensor ---------------- */
static Value *b_tzeros(Value **a, int n) {
    if (n != 2) zerr("zeros(r,c)");
    return v_ten(t_new((int)numv(a[0]), (int)numv(a[1])));
}
static Value *b_tones(Value **a, int n) {
    if (n != 2) zerr("ones(r,c)");
    Tensor *t = t_new((int)numv(a[0]), (int)numv(a[1]));
    for (size_t i = 0; i < (size_t)t->r * t->c; i++) t->d[i] = 1.0;
    return v_ten(t);
}
static Value *b_trandn(Value **a, int n) {
    if (n != 2) zerr("randn(r,c)");
    Tensor *t = t_new((int)numv(a[0]), (int)numv(a[1]));
    for (size_t i = 0; i < (size_t)t->r * t->c; i++) t->d[i] = rnd_normal(0.5);
    return v_ten(t);
}
static Value *b_tfrom(Value **a, int n) {
    if (n < 1 || a[0]->t != V_TAB) zerr("tensor.from(table)");
    Table *t = a[0]->tab;
    if (!t->arr.n) return v_ten(t_new(0, 0));
    Value *first = (Value *)t->arr.d[0];
    if (first->t != V_TAB) {
        int C = t->arr.n;
        Tensor *o = t_new(1, C);
        for (int j = 0; j < C; j++) o->d[j] = numv((Value *)t->arr.d[j]);
        return v_ten(o);
    }
    int R = t->arr.n, C = -1;
    for (int i = 0; i < R; i++) {
        Value *row = (Value *)t->arr.d[i];
        if (row->t != V_TAB) zerr("bad 2D table");
        if (C < 0) C = row->tab->arr.n;
        if (row->tab->arr.n != C) zerr("row length mismatch");
    }
    Tensor *o = t_new(R, C);
    for (int i = 0; i < R; i++) {
        Table *row = ((Value *)t->arr.d[i])->tab;
        for (int j = 0; j < C; j++) o->d[(size_t)i * C + j] = numv((Value *)row->arr.d[j]);
    }
    return v_ten(o);
}
static Value *b_tcopy(Value **a, int n) {
    if (n < 2) zerr("tensor.copy_from(dst, src)");
    Tensor *d = tenv(a[0]), *s = tenv(a[1]);
    if ((size_t)d->r * d->c != (size_t)s->r * s->c)
        zerr("tensor.copy_from: size mismatch %d vs %d", d->r * d->c, s->r * s->c);
    d->r = s->r; d->c = s->c;
    memcpy(d->d, s->d, (size_t)s->r * s->c * sizeof(double));
    return v_ref(a[0]);
}
static Value *b_tload_tokens(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("tensor.load_tokens(path[, dtype])");
    const char *dt = (n > 1 && a[1]->t == V_STR) ? a[1]->s : "uint16";
    size_t esz = 2;
    if (!strcmp(dt, "uint16") || !strcmp(dt, "i16")) esz = 2;
    else if (!strcmp(dt, "uint32") || !strcmp(dt, "i32")) esz = 4;
    else if (!strcmp(dt, "i64")) esz = 8;
    else zerr("dtype must be uint16/i16/uint32/i32/i64");

    long long sz = path_size(a[0]->s);
    if (sz < 0) zerr("cannot open: %s", a[0]->s);
    char *buf = read_file_all(a[0]->s);
    size_t cnt = (size_t)sz / esz;
    Tensor *t = t_new((int)cnt, 1);
    for (size_t i = 0; i < cnt; i++) {
        const char *p = buf + i * esz;
        double v = 0;
        if (esz == 2) { uint16_t u; memcpy(&u, p, 2); v = !strcmp(dt, "i16") ? (double)(int16_t)u : (double)u; }
        else if (esz == 4) { uint32_t u; memcpy(&u, p, 4); v = !strcmp(dt, "i32") ? (double)(int32_t)u : (double)u; }
        else { uint64_t u; memcpy(&u, p, 8); v = (double)(int64_t)u; }
        t->d[i] = v;
    }
    free(buf);
    return v_ten(t);
}

/* ---------------- 算子 ---------------- */
#define UN_TENSOR(NAME, CALL) \
    static Value *b_##NAME(Value **a, int n) { (void)n; return v_ten(CALL(tenv(a[0]))); }
UN_TENSOR(relu, t_relu)
UN_TENSOR(sigmoid, t_sigmoid)
UN_TENSOR(tanh, t_tanh)
UN_TENSOR(softmax, t_softmax)
UN_TENSOR(transpose, t_transpose)

static Value *b_matmul(Value **a, int n) { if (n < 2) zerr("matmul(a,b)"); return v_ten(t_matmul(tenv(a[0]), tenv(a[1]))); }
static Value *b_reshape(Value **a, int n) { if (n < 3) zerr("reshape(x,r,c)"); return v_ten(t_reshape(tenv(a[0]), (int)numv(a[1]), (int)numv(a[2]))); }
static Value *b_slice(Value **a, int n) {
    if (n < 5) zerr("slice(x,r0,r1,c0,c1)");
    return v_ten(t_slice(tenv(a[0]), (int)numv(a[1]), (int)numv(a[2]), (int)numv(a[3]), (int)numv(a[4])));
}
static Value *b_cat(Value **a, int n) { if (n < 3) zerr("cat(a,b,axis)"); return v_ten(t_cat(tenv(a[0]), tenv(a[1]), (int)numv(a[2]))); }
static Value *b_sum(Value **a, int n) { if (n < 2) zerr("sum(x,axis)"); return v_ten(t_sum(tenv(a[0]), (int)numv(a[1]))); }
static Value *b_mean(Value **a, int n) { if (n < 2) zerr("mean(x,axis)"); return v_ten(t_mean(tenv(a[0]), (int)numv(a[1]))); }
static Value *b_argmax(Value **a, int n) { if (n < 2) zerr("argmax(x,axis)"); return v_ten(t_argmax(tenv(a[0]), (int)numv(a[1]))); }
static Value *b_smassk(Value **a, int n) { if (n < 2) zerr("softmax_mask(x,mask)"); return v_ten(t_softmax_mask(tenv(a[0]), tenv(a[1]))); }
static Value *b_lnorm(Value **a, int n) {
    if (n < 3) zerr("layernorm(x,gamma,beta[,eps])");
    double eps = n > 3 ? numv(a[3]) : 1e-5;
    return v_ten(t_layernorm(tenv(a[0]), tenv(a[1]), tenv(a[2]), eps));
}
static Value *b_emb(Value **a, int n) { if (n < 2) zerr("embedding(table,idx)"); return v_ten(t_embedding(tenv(a[0]), tenv(a[1]))); }
static Value *b_mse(Value **a, int n) { if (n < 2) zerr("mse(p,t)"); return v_ten(t_mse(tenv(a[0]), tenv(a[1]))); }
static Value *b_ce(Value **a, int n) { if (n < 2) zerr("cross_entropy(logits,target)"); return v_ten(t_cross_entropy(tenv(a[0]), tenv(a[1]))); }
static Value *b_backward(Value **a, int n) { if (n < 1) zerr("backward(loss)"); backward(tenv(a[0])); return v_nil(); }
static Value *b_zerograd(Value **a, int n) { if (n < 1) zerr("zero_grad(t)"); zero_grad(tenv(a[0])); return v_nil(); }
static Value *b_sgd(Value **a, int n) { if (n < 2) zerr("sgd_step(t,lr)"); sgd_step(tenv(a[0]), numv(a[1])); return v_nil(); }
static Value *b_adamw(Value **a, int n) {
    if (n < 6) zerr("adamw_step(t,lr,b1,b2,eps,wd)");
    adamw_step(tenv(a[0]), numv(a[1]), numv(a[2]), numv(a[3]), numv(a[4]), numv(a[5]));
    return v_nil();
}
static Value *b_gns(Value **a, int n) { if (n < 1) zerr("grad_norm_sq(t)"); return v_num(grad_norm_sq(tenv(a[0]))); }
static Value *b_scg(Value **a, int n) { if (n < 2) zerr("scale_grad(t,s)"); scale_grad(tenv(a[0]), numv(a[1])); return v_nil(); }

/* ---------------- table ---------------- */
static Value *b_tinsert(Value **a, int n) {
    if (n < 2 || a[0]->t != V_TAB) zerr("table.insert");
    vec_push(&a[0]->tab->arr, v_ref(a[1]));
    return v_nil();
}
static Value *b_tremove(Value **a, int n) {
    if (n < 1 || a[0]->t != V_TAB) zerr("table.remove");
    Table *t = a[0]->tab;
    if (!t->arr.n) return v_nil();
    Value *last = (Value *)t->arr.d[--t->arr.n];
    return last;   /* 交还所有权 */
}
static Value *b_tconcat(Value **a, int n) {
    if (n < 1 || a[0]->t != V_TAB) zerr("table.concat");
    char *sep = n > 1 ? tostr(a[1]) : xstrdup("");
    SB sb; sb_init(&sb);
    Table *t = a[0]->tab;
    for (int i = 0; i < t->arr.n; i++) {
        if (i) sb_str(&sb, sep);
        char *s = tostr((Value *)t->arr.d[i]);
        sb_str(&sb, s);
        free(s);
    }
    free(sep);
    return v_str_take(sb_take(&sb));
}
static Value *b_tget(Value **a, int n) {
    if (n < 2 || a[0]->t != V_TAB) zerr("table.get");
    char *k = tostr(a[1]);
    Value *r = tab_get_s(a[0]->tab, k);
    free(k);
    return r ? v_ref(r) : v_nil();
}

/* ---------------- math ---------------- */
#define MATH1(NAME, EXPR) static Value *b_m_##NAME(Value **a, int n) { (void)n; return v_num(EXPR); }
MATH1(exp, exp(numv(a[0])))
MATH1(log, log(numv(a[0])))
MATH1(sqrt, sqrt(numv(a[0])))
MATH1(abs, fabs(numv(a[0])))
MATH1(floor, floor(numv(a[0])))
MATH1(ceil, ceil(numv(a[0])))
MATH1(sin, sin(numv(a[0])))
MATH1(cos, cos(numv(a[0])))

/* ---------------- string ---------------- */
static Value *b_s_sub(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("string.sub(s, i[, j])");
    const char *s = a[0]->s;
    int len = (int)strlen(s);
    int i = n > 1 ? (int)numv(a[1]) : 1;
    int j = n > 2 ? (int)numv(a[2]) : len;
    if (i < 0) i = len + i + 1;
    if (j < 0) j = len + j + 1;
    if (i < 1) i = 1;
    if (i > len) return v_str("");
    if (j > len) j = len;
    if (j < i) return v_str("");
    return v_str_take(z_strndup(s + i - 1, (size_t)(j - i + 1)));
}
static Value *b_s_len(Value **a, int n) { (void)n; char *s = tostr(a[0]); int L = (int)strlen(s); free(s); return v_num(L); }
static Value *b_s_find(Value **a, int n) {
    if (n < 2) zerr("string.find(s, pat)");
    char *s = tostr(a[0]), *p = tostr(a[1]);
    char *hit = *p ? strstr(s, p) : NULL;
    Value *r = v_num(hit ? (double)(hit - s + 1) : 0.0);
    free(s); free(p);
    return r;
}
static Value *b_s_split(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("string.split(s[, sep])");
    const char *sep = (n > 1 && a[1]->t == V_STR) ? a[1]->s : "\n";
    Table *tb = tab_new();
    const char *s = a[0]->s;
    if (!*sep) {
        for (const char *p = s; *p; p++) { char b[2] = { *p, 0 }; vec_push(&tb->arr, v_str(b)); }
        return v_tab(tb);
    }
    size_t sl = strlen(sep);
    const char *start = s;
    for (;;) {
        const char *p = strstr(start, sep);
        if (!p) { vec_push(&tb->arr, v_str_take(z_strndup(start, strlen(start)))); break; }
        vec_push(&tb->arr, v_str_take(z_strndup(start, (size_t)(p - start))));
        start = p + sl;
    }
    return v_tab(tb);
}
static Value *b_s_trim(Value **a, int n) {
    (void)n;
    char *s = tostr(a[0]);
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    char *e = p + strlen(p);
    while (e > p && isspace((unsigned char)e[-1])) e--;
    Value *r = v_str_take(z_strndup(p, (size_t)(e - p)));
    free(s);
    return r;
}
static Value *b_s_startswith(Value **a, int n) {
    if (n < 2) zerr("string.startswith(s, p)");
    char *s = tostr(a[0]), *p = tostr(a[1]);
    int ok = (strncmp(s, p, strlen(p)) == 0);
    free(s); free(p);
    return v_bool(ok);
}
/* 供 s:method(...) 语法复用 */
Value *string_dispatch(const char *name, Value **args, int nargs) {
    if (!strcmp(name, "sub")) return b_s_sub(args, nargs);
    if (!strcmp(name, "len")) return b_s_len(args, nargs);
    if (!strcmp(name, "find")) return b_s_find(args, nargs);
    if (!strcmp(name, "split")) return b_s_split(args, nargs);
    if (!strcmp(name, "trim")) return b_s_trim(args, nargs);
    if (!strcmp(name, "startswith")) return b_s_startswith(args, nargs);
    zerr("unknown string method: %s", name);
    return NULL;
}

/* ---------------- io ---------------- */
static Value *b_io_exists(Value **a, int n) { return v_bool(n && a[0]->t == V_STR && path_exists(a[0]->s)); }
static Value *b_io_isfile(Value **a, int n) { return v_bool(n && a[0]->t == V_STR && path_is_file(a[0]->s)); }
static Value *b_io_isdir(Value **a, int n) { return v_bool(n && a[0]->t == V_STR && path_exists(a[0]->s) && !path_is_file(a[0]->s)); }
static Value *b_io_mkdir(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("io.mkdir(path)");
    return v_bool(path_make_dirs(a[0]->s));
}
static Value *b_io_abs(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("io.abs(path)");
    return v_str_take(path_abs(a[0]->s));
}
static Value *b_io_size(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("io.size(path)");
    return v_num((double)path_size(a[0]->s));
}
static Value *b_io_read(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("io.read_text(path)");
    char *buf = read_file_all(a[0]->s);
    if (!buf) zerr("cannot open: %s", a[0]->s);
    return v_str_take(buf);
}
static Value *b_io_write(Value **a, int n) {
    if (n < 2 || a[0]->t != V_STR) zerr("io.write_text(path, text)");
    char *s = tostr(a[1]);
    FILE *f = fopen(a[0]->s, "wb");
    if (!f) { free(s); zerr("cannot write: %s", a[0]->s); }
    fwrite(s, 1, strlen(s), f);
    fclose(f);
    free(s);
    return v_bool(1);
}
static Value *b_io_lines(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("io.lines(path)");
    char *buf = read_file_all(a[0]->s);
    if (!buf) zerr("cannot open: %s", a[0]->s);
    Table *tb = tab_new();
    char *p = buf;
    while (*p) {
        char *e = strchr(p, '\n');
        int len = e ? (int)(e - p) : (int)strlen(p);
        if (len > 0 && p[len - 1] == '\r') len--;
        if (e || len > 0) vec_push(&tb->arr, v_str_take(z_strndup(p, (size_t)len)));
        if (!e) break;
        p = e + 1;
    }
    free(buf);
    return v_tab(tb);
}
static Value *b_io_save(Value **a, int n) {
    if (n < 2 || a[0]->t != V_STR || a[1]->t != V_TAB) zerr("io.save_params(path, params)");
    char *par = path_parent(a[0]->s);
    path_make_dirs(par);
    free(par);
    FILE *f = fopen(a[0]->s, "wb");
    if (!f) zerr("cannot write: %s", a[0]->s);
    fwrite("ZNPC", 1, 4, f);
    int32_t cnt = a[1]->tab->arr.n;
    fwrite(&cnt, sizeof cnt, 1, f);
    for (int i = 0; i < cnt; i++) {
        Value *v = (Value *)a[1]->tab->arr.d[i];
        if (v->t != V_TEN) { fclose(f); zerr("save_params: element is not a tensor"); }
        Tensor *t = v->ten;
        int32_t r = t->r, c = t->c;
        fwrite(&r, sizeof r, 1, f);
        fwrite(&c, sizeof c, 1, f);
        fwrite(t->d, sizeof(double), (size_t)r * c, f);
    }
    fclose(f);
    return v_bool(1);
}
static Value *b_io_load(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("io.load_params(path)");
    FILE *f = fopen(a[0]->s, "rb");
    if (!f) zerr("cannot open: %s", a[0]->s);
    char magic[4] = { 0 };
    int32_t cnt = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "ZNPC", 4) != 0) { fclose(f); zerr("bad checkpoint magic: %s", a[0]->s); }
    if (fread(&cnt, sizeof cnt, 1, f) != 1 || cnt < 0 || cnt > 100000) { fclose(f); zerr("bad tensor count"); }
    Table *tb = tab_new();
    for (int32_t i = 0; i < cnt; i++) {
        int32_t r = 0, c = 0;
        if (fread(&r, sizeof r, 1, f) != 1 || fread(&c, sizeof c, 1, f) != 1) { fclose(f); zerr("checkpoint truncated at tensor %d", i); }
        Tensor *t = t_new(r, c);
        if (fread(t->d, sizeof(double), (size_t)r * c, f) != (size_t)r * c) { t_unref(t); fclose(f); zerr("checkpoint truncated at tensor %d", i); }
        vec_push(&tb->arr, v_ten(t));
    }
    fclose(f);
    return v_tab(tb);
}

/* ---------------- os ---------------- */
static Value *b_os_getenv(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("os.getenv(name)");
    const char *v = getenv(a[0]->s);
    return v ? v_str(v) : v_nil();
}
static Value *b_os_args(Value **a, int n) {
    (void)a; (void)n;
    Table *tb = tab_new();
    for (int i = 0; i < g_argv.n; i++) vec_push(&tb->arr, v_str((char *)g_argv.d[i]));
    return v_tab(tb);
}
static Value *b_os_time(Value **a, int n) {
    (void)a; (void)n;
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return v_num((double)((long long)tv.tv_sec * 1000 + tv.tv_usec / 1000));
}

/* ---------------- vocab ---------------- */
static int count_lines(const char *path, Table *tokens, HM *map) {
    char *buf = read_file_all(path);
    if (!buf) zerr("cannot open: %s", path);
    int cnt = 0;
    char *p = buf;
    while (*p) {
        char *e = strchr(p, '\n');
        int len = e ? (int)(e - p) : (int)strlen(p);
        if (len > 0 && p[len - 1] == '\r') len--;
        if (len > 0) {
            char *line = z_strndup(p, (size_t)len);
            if (tokens) vec_push(&tokens->arr, v_str(line));
            if (map) hm_put(map, line, (void *)(size_t)(cnt + 1));
            free(line);
            cnt++;
        }
        if (!e) break;
        p = e + 1;
    }
    free(buf);
    return cnt;
}
static Value *b_vcount(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("vocab.count(path)");
    return v_num(count_lines(a[0]->s, NULL, NULL));
}
static Value *b_vtokens(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("vocab.tokens(path)");
    Table *tb = tab_new();
    count_lines(a[0]->s, tb, NULL);
    return v_tab(tb);
}
static Value *b_vmap(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("vocab.load_map(path)");
    HM m; hm_init(&m, 256);
    count_lines(a[0]->s, NULL, &m);
    Table *tb = tab_new();
    for (int bi = 0; bi < m.nb; bi++)
        for (HME *e = m.b[bi]; e; e = e->next)
            tab_set_s(tb, e->key, v_num((double)((size_t)e->val - 1)));
    hm_free(&m, NULL);
    return v_tab(tb);
}

/* ---------------- 模块相关内建 ---------------- */
static Value *b_require(Value **a, int n) {
    if (n < 1 || a[0]->t != V_STR) zerr("require(path)");
    return v_tab(load_module(a[0]->s));
}
static Vec g_module_paths;   /* 已加载模块路径，供 loaded_modules() */
static Value *b_loaded(Value **a, int n) {
    (void)a; (void)n;
    Table *tb = tab_new();
    for (int i = 0; i < g_module_paths.n; i++) vec_push(&tb->arr, v_str((char *)g_module_paths.d[i]));
    return v_tab(tb);
}
static Value *b_cur_script(Value **a, int n) {
    (void)a; (void)n;
    return v_str(g_current_file ? g_current_file : "");
}

/* ---------------- 注册 ---------------- */
static void install_builtins(void) {
    g_root = env_new(NULL);

    def_g("print", b_print);
    def_g("tostring", b_tostring);
    def_g("tonumber", b_tonumber);
    def_g("assert", b_assert);
    def_g("error", b_error);
    def_g("pcall", b_pcall);
    def_g("set_threads", b_set_threads);
    def_g("get_threads", b_get_threads);
    def_g("require", b_require);
    def_g("loaded_modules", b_loaded);
    def_g("current_script", b_cur_script);

    Table *tt = tab_new();
    def_t(tt, "zeros", b_tzeros);
    def_t(tt, "ones", b_tones);
    def_t(tt, "randn", b_trandn);
    def_t(tt, "from", b_tfrom);
    def_t(tt, "copy_from", b_tcopy);
    def_t(tt, "load_tokens", b_tload_tokens);
    Value *ttv = v_tab(tt);
    env_define(g_root, "tensor", ttv);
    env_define(g_root, "torch", ttv);
    v_unref(ttv);

    Table *tb = tab_new();
    def_t(tb, "insert", b_tinsert);
    def_t(tb, "remove", b_tremove);
    def_t(tb, "concat", b_tconcat);
    def_t(tb, "get", b_tget);
    Value *tbv = v_tab(tb);
    env_define(g_root, "table", tbv);
    v_unref(tbv);

    Table *mt = tab_new();
    def_t(mt, "exp", b_m_exp);
    def_t(mt, "log", b_m_log);
    def_t(mt, "sqrt", b_m_sqrt);
    def_t(mt, "abs", b_m_abs);
    def_t(mt, "floor", b_m_floor);
    def_t(mt, "ceil", b_m_ceil);
    def_t(mt, "sin", b_m_sin);
    def_t(mt, "cos", b_m_cos);
    Value *mtv = v_tab(mt);
    env_define(g_root, "math", mtv);
    v_unref(mtv);

    Table *st = tab_new();
    def_t(st, "sub", b_s_sub);
    def_t(st, "len", b_s_len);
    def_t(st, "find", b_s_find);
    def_t(st, "split", b_s_split);
    def_t(st, "trim", b_s_trim);
    def_t(st, "startswith", b_s_startswith);
    Value *stv = v_tab(st);
    env_define(g_root, "string", stv);
    v_unref(stv);

    Table *iot = tab_new();
    def_t(iot, "exists", b_io_exists);
    def_t(iot, "is_file", b_io_isfile);
    def_t(iot, "is_dir", b_io_isdir);
    def_t(iot, "mkdir", b_io_mkdir);
    def_t(iot, "abs", b_io_abs);
    def_t(iot, "size", b_io_size);
    def_t(iot, "read_text", b_io_read);
    def_t(iot, "write_text", b_io_write);
    def_t(iot, "lines", b_io_lines);
    def_t(iot, "save_params", b_io_save);
    def_t(iot, "load_params", b_io_load);
    Value *iotv = v_tab(iot);
    env_define(g_root, "io", iotv);
    v_unref(iotv);

    Table *ost = tab_new();
    def_t(ost, "getenv", b_os_getenv);
    def_t(ost, "args", b_os_args);
    def_t(ost, "time", b_os_time);
    Value *ostv = v_tab(ost);
    env_define(g_root, "os", ostv);
    v_unref(ostv);

    Table *vt = tab_new();
    def_t(vt, "count", b_vcount);
    def_t(vt, "tokens", b_vtokens);
    def_t(vt, "load_map", b_vmap);
    Value *vtv = v_tab(vt);
    env_define(g_root, "vocab", vtv);
    v_unref(vtv);

    def_g("relu", b_relu);
    def_g("sigmoid", b_sigmoid);
    def_g("tanh", b_tanh);
    def_g("softmax", b_softmax);
    def_g("transpose", b_transpose);
    def_g("matmul", b_matmul);
    def_g("reshape", b_reshape);
    def_g("slice", b_slice);
    def_g("cat", b_cat);
    def_g("sum", b_sum);
    def_g("mean", b_mean);
    def_g("argmax", b_argmax);
    def_g("softmax_mask", b_smassk);
    def_g("layernorm", b_lnorm);
    def_g("embedding", b_emb);
    def_g("mse", b_mse);
    def_g("cross_entropy", b_ce);
    def_g("backward", b_backward);
    def_g("zero_grad", b_zerograd);
    def_g("sgd_step", b_sgd);
    def_g("adamw_step", b_adamw);
    def_g("grad_norm_sq", b_gns);
    def_g("scale_grad", b_scg);
}
static const char* PRELUDE =
    "\n"
    "nn = {}\n"
    "optim = {}\n"
    "\n"
    "function nn.Linear(in_dim, out_dim, bias)\n"
    "    local w = tensor.randn(in_dim, out_dim) * 0.3\n"
    "    local b = nil\n"
    "    if bias ~= false then b = tensor.zeros(1, out_dim) end\n"
    "\n"
    "    local m = {w = w, b = b}\n"
    "\n"
    "    function m:forward(x)\n"
    "        local y = matmul(x, self.w)\n"
    "        if self.b then y = y + self.b end\n"
    "        return y\n"
    "    end\n"
    "\n"
    "    function m:parameters()\n"
    "        if self.b then return {self.w, self.b} end\n"
    "        return {self.w}\n"
    "    end\n"
    "\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.ReLU()\n"
    "    local m = {}\n"
    "    function m:forward(x) return relu(x) end\n"
    "    function m:parameters() return {} end\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.Sigmoid()\n"
    "    local m = {}\n"
    "    function m:forward(x) return sigmoid(x) end\n"
    "    function m:parameters() return {} end\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.Tanh()\n"
    "    local m = {}\n"
    "    function m:forward(x) return tanh(x) end\n"
    "    function m:parameters() return {} end\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.LayerNorm(dim)\n"
    "    local g = tensor.ones(1, dim)\n"
    "    local b = tensor.zeros(1, dim)\n"
    "    local m = {g = g, b = b}\n"
    "\n"
    "    function m:forward(x)\n"
    "        return layernorm(x, self.g, self.b, 1e-5)\n"
    "    end\n"
    "\n"
    "    function m:parameters() return {self.g, self.b} end\n"
    "\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.Embedding(vocab, dim)\n"
    "    local w = tensor.randn(vocab, dim) * 0.02\n"
    "    local m = {w = w}\n"
    "\n"
    "    function m:forward(idx) return embedding(self.w, idx) end\n"
    "    function m:parameters() return {self.w} end\n"
    "\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.Sequential(layers)\n"
    "    local m = {layers = layers}\n"
    "\n"
    "    function m:forward(x)\n"
    "        local y = x\n"
    "        for i = 1, #self.layers do\n"
    "            y = self.layers[i]:forward(y)\n"
    "        end\n"
    "        return y\n"
    "    end\n"
    "\n"
    "    function m:parameters()\n"
    "        local ps = {}\n"
    "        for i = 1, #self.layers do\n"
    "            local sub = self.layers[i]:parameters()\n"
    "            for j = 1, #sub do\n"
    "                table.insert(ps, sub[j])\n"
    "            end\n"
    "        end\n"
    "        return ps\n"
    "    end\n"
    "\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.MSELoss()\n"
    "    local m = {}\n"
    "    function m:forward(pred, target) return mse(pred, target) end\n"
    "    return m\n"
    "end\n"
    "\n"
    "function nn.CrossEntropyLoss()\n"
    "    local m = {}\n"
    "    function m:forward(logits, target) return cross_entropy(logits, target) end\n"
    "    return m\n"
    "end\n"
    "\n"
    "function make_causal_mask(T)\n"
    "    local rows = {}\n"
    "    for i = 1, T do\n"
    "        local row = {}\n"
    "        for j = 1, T do\n"
    "            if j <= i then table.insert(row, 1) else table.insert(row, 0) end\n"
    "        end\n"
    "        table.insert(rows, row)\n"
    "    end\n"
    "    return tensor.from(rows)\n"
    "end\n"
    "\n"
    "function nn.MultiHeadAttention(embed_dim, num_heads)\n"
    "    local head_dim = math.floor(embed_dim / num_heads)\n"
    "    local wq = tensor.randn(embed_dim, embed_dim) * 0.1\n"
    "    local wk = tensor.randn(embed_dim, embed_dim) * 0.1\n"
    "    local wv = tensor.randn(embed_dim, embed_dim) * 0.1\n"
    "    local wo = tensor.randn(embed_dim, embed_dim) * 0.1\n"
    "\n"
    "    local m = {\n"
    "        wq = wq, wk = wk, wv = wv, wo = wo,\n"
    "        embed_dim = embed_dim,\n"
    "        num_heads = num_heads,\n"
    "        head_dim = head_dim\n"
    "    }\n"
    "\n"
    "    function m:forward(x)\n"
    "        local T = x:shape()[1]\n"
    "        local q = matmul(x, self.wq)\n"
    "        local k = matmul(x, self.wk)\n"
    "        local v = matmul(x, self.wv)\n"
    "\n"
    "        local mask = make_causal_mask(T)\n"
    "        local heads = {}\n"
    "\n"
    "        for h = 0, self.num_heads - 1 do\n"
    "            local c0 = h * self.head_dim\n"
    "            local c1 = (h + 1) * self.head_dim\n"
    "            local qh = slice(q, 0, T, c0, c1)\n"
    "            local kh = slice(k, 0, T, c0, c1)\n"
    "            local vh = slice(v, 0, T, c0, c1)\n"
    "\n"
    "            local scores = matmul(qh, transpose(kh)) / math.sqrt(self.head_dim)\n"
    "            local att = softmax_mask(scores, mask)\n"
    "            local out_h = matmul(att, vh)\n"
    "            table.insert(heads, out_h)\n"
    "        end\n"
    "\n"
    "        local out = heads[1]\n"
    "        for h = 2, self.num_heads do\n"
    "            out = cat(out, heads[h], 1)\n"
    "        end\n"
    "\n"
    "        return matmul(out, self.wo)\n"
    "    end\n"
    "\n"
    "    function m:parameters() return {self.wq, self.wk, self.wv, self.wo} end\n"
    "\n"
    "    return m\n"
    "end\n"
    "\n"
    "function optim.SGD(params, lr)\n"
    "    local o = {params = params, lr = lr}\n"
    "\n"
    "    function o:zero_grad()\n"
    "        for i = 1, #self.params do zero_grad(self.params[i]) end\n"
    "    end\n"
    "\n"
    "    function o:step()\n"
    "        for i = 1, #self.params do sgd_step(self.params[i], self.lr) end\n"
    "    end\n"
    "\n"
    "    return o\n"
    "end\n"
    "\n"
    "function optim.AdamW(params, lr)\n"
    "    local o = {params = params, lr = lr}\n"
    "\n"
    "    function o:zero_grad()\n"
    "        for i = 1, #self.params do zero_grad(self.params[i]) end\n"
    "    end\n"
    "\n"
    "    function o:step()\n"
    "        for i = 1, #self.params do\n"
    "            adamw_step(self.params[i], self.lr, 0.9, 0.999, 1e-8, 0.01)\n"
    "        end\n"
    "    end\n"
    "\n"
    "    return o\n"
    "end\n"
    "\n"
    "function optim.clip_grad_norm(params, max_norm)\n"
    "    local total = 0\n"
    "    for i = 1, #params do\n"
    "        total = total + grad_norm_sq(params[i])\n"
    "    end\n"
    "    local total_norm = math.sqrt(total)\n"
    "    if total_norm > max_norm then\n"
    "        local s = max_norm / (total_norm + 1e-6)\n"
    "        for i = 1, #params do\n"
    "            scale_grad(params[i], s)\n"
    "        end\n"
    "    end\n"
    "    return total_norm\n"
    "end\n"
    "\n"
    "-- ============================================================\n"
    "-- 路径 / 参数 / 词表（解决 \"未找到 vocab.txt，沿用 vocab_size=32000\"）\n"
    "-- ============================================================\n"
    "function dirname(p)\n"
    "    local last = 0\n"
    "    local i = 1\n"
    "    while i <= #p do\n"
    "        if string.sub(p, i, i) == \"/\" then last = i end\n"
    "        i = i + 1\n"
    "    end\n"
    "    if last == 0 then return \"\" end\n"
    "    if last == 1 then return \"/\" end\n"
    "    return string.sub(p, 1, last - 1)\n"
    "end\n"
    "\n"
    "function basename(p)\n"
    "    local d = dirname(p)\n"
    "    if d == \"\" then return p end\n"
    "    return string.sub(p, #d + 2)\n"
    "end\n"
    "\n"
    "-- 把 [\"--data\",\"/a/b.bin\",\"--steps=2\"] 解析成 {data=\"/a/b.bin\", steps=\"2\"}\n"
    "function parse_args(argv)\n"
    "    local out = {}\n"
    "    local i = 1\n"
    "    while i <= #argv do\n"
    "        local a = tostring(argv[i])\n"
    "        if string.startswith(a, \"--\") then\n"
    "            local key = string.sub(a, 3)\n"
    "            local eq = string.find(key, \"=\")\n"
    "            if eq > 0 then\n"
    "                out[string.sub(key, 1, eq - 1)] = string.sub(key, eq + 1)\n"
    "            else\n"
    "                out[key] = tostring(argv[i + 1])\n"
    "                i = i + 1\n"
    "            end\n"
    "        end\n"
    "        i = i + 1\n"
    "    end\n"
    "    return out\n"
    "end\n"
    "\n"
    "-- 依次尝试候选路径，返回第一个真实存在的文件\n"
    "function first_existing(cands)\n"
    "    for i = 1, #cands do\n"
    "        local p = cands[i]\n"
    "        if p ~= nil and p ~= \"\" and io.is_file(p) then return p end\n"
    "    end\n"
    "    return nil\n"
    "end\n"
    "\n"
    "-- 核心：不管 --vocab 传的是文件、目录、还是根本不存在，都能兜住\n"
    "function find_vocab(preferred, project_root)\n"
    "    local cands = {}\n"
    "\n"
    "    if preferred ~= nil and preferred ~= \"\" then\n"
    "        table.insert(cands, preferred)\n"
    "        if io.is_dir(preferred) then\n"
    "            table.insert(cands, preferred .. \"/vocab.txt\")\n"
    "            table.insert(cands, preferred .. \"/tokenizer/vocab.txt\")\n"
    "        end\n"
    "        local d = dirname(preferred)\n"
    "        if d ~= \"\" then\n"
    "            table.insert(cands, d .. \"/vocab.txt\")\n"
    "            table.insert(cands, d .. \"/tokenizer/vocab.txt\")\n"
    "        end\n"
    "        local b = basename(preferred)\n"
    "        if b ~= \"vocab.txt\" then\n"
    "            table.insert(cands, dirname(preferred) .. \"/vocab.txt\")\n"
    "        end\n"
    "    end\n"
    "\n"
    "    if project_root ~= nil and project_root ~= \"\" then\n"
    "        table.insert(cands, project_root .. \"/tokenizer/vocab.txt\")\n"
    "        table.insert(cands, project_root .. \"/vocab.txt\")\n"
    "        table.insert(cands, project_root .. \"/data/vocab.txt\")\n"
    "    end\n"
    "\n"
    "    table.insert(cands, \"vocab.txt\")\n"
    "    table.insert(cands, \"tokenizer/vocab.txt\")\n"
    "    table.insert(cands, \"./tokenizer/vocab.txt\")\n"
    "\n"
    "    local found = first_existing(cands)\n"
    "    if found ~= nil then return found end\n"
    "\n"
    "    print(\"[ERROR] vocab.txt 定位失败。已尝试以下路径：\")\n"
    "    for i = 1, #cands do\n"
    "        if cands[i] ~= nil and cands[i] ~= \"\" then\n"
    "            print(\"        - \" .. cands[i])\n"
    "        end\n"
    "    end\n"
    "    print(\"[HINT] 先跑 ls -l 确认文件真名；Android 共享存储需先执行 termux-setup-storage\")\n"
    "    return nil\n"
    "end\n"
    "\n"
    "-- 返回 {path=..., size=...}；失败返回 nil（而不是悄悄用 32000）\n"
    "function resolve_vocab(preferred, project_root)\n"
    "    local p = find_vocab(preferred, project_root)\n"
    "    if p == nil then return nil end\n"
    "\n"
    "    local n = vocab.count(p)\n"
    "    if n <= 0 then\n"
    "        print(\"[ERROR] 词表为空（0 行）: \" .. p)\n"
    "        return nil\n"
    "    end\n"
    "\n"
    "    -- 数据里的最大 token id 必须 < 词表大小，否则 embedding 会越界/错位\n"
    "    print(\"[INFO] vocab: \" .. p .. \"  tokens=\" .. n)\n"
    "    return {path = p, size = n}\n"
    "end\n"
    "\n"
    "function check_tokens_vs_vocab(tokens, vocab_size)\n"
    "    local mx = tokens:max()\n"
    "    if mx < 0 then\n"
    "        print(\"[ERROR] 语料为空，无法校验 token id 范围\")\n"
    "        return false\n"
    "    end\n"
    "    if mx >= vocab_size then\n"
    "        print(\"[ERROR] token 最大值 \" .. mx .. \" >= vocab_size \" .. vocab_size ..\n"
    "              \"，词表与语料不匹配，训练会静默错位\")\n"
    "        return false\n"
    "    end\n"
    "    print(\"[INFO] token id 范围 0..\" .. mx .. \"，与 vocab_size=\" .. vocab_size .. \" 匹配\")\n"
    "    return true\n"
    "end\n"
    "\n";
/* ============================================================
 * 第五部分：模块系统 + 入口
 *   谁能被导入 -> 模块顶层环境 parent = g_root
 *   导入一次还是多次 -> g_modules 缓存（key 用 realpath 规范化）
 *   路径怎么找 -> 当前文件同级 / $ZML_PATH / 默认 share / cwd
 * ============================================================ */
typedef struct { char *path; Table *exports; } Module;
static HM g_modules;
static Vec g_loading;      /* char* 正在加载的链，用于循环检测 */

static char *expand_home(const char *p) {
    if (p[0] == '~') {
        const char *h = getenv("HOME");
        if (h && *h) return xfmt("%s%s", h, p + 1);
    }
    return xstrdup(p);
}
static void split_colon(const char *v, Vec *out) {
    const char *start = v;
    for (;;) {
        const char *c = strchr(start, ':');
        size_t len = c ? (size_t)(c - start) : strlen(start);
        if (len) vec_push(out, z_strndup(start, len));
        if (!c) break;
        start = c + 1;
    }
}

static char *resolve_module_path(const char *spec, Vec *tried) {
    char *raw = expand_home(spec);
    SB sb; sb_init(&sb);
    sb_str(&sb, raw);
    char *sbp = sb_cstr(&sb);
    const char *base = strrchr(sbp, '/');
    base = base ? base + 1 : sbp;
    if (!strchr(base, '.')) sb_str(&sb, ".zml");
    char *s = sb_take(&sb);
    free(raw);

    Vec cands; vec_init(&cands);
    if (s[0] == '/') {
        vec_push(&cands, xstrdup(s));
    } else {
        char *cur = g_current_file ? path_parent(g_current_file) : xstrdup(".");
        vec_push(&cands, xfmt("%s/%s", cur, s));
        free(cur);

        Vec dirs; vec_init(&dirs);
        const char *zp = getenv("ZML_PATH");
        if (zp && *zp) split_colon(zp, &dirs);
        for (int i = 0; i < dirs.n; i++) {
            vec_push(&cands, xfmt("%s/%s", (char *)dirs.d[i], s));
            free(dirs.d[i]);
        }
        vec_free(&dirs);
        vec_push(&cands, xfmt("%s/%s", ZML_DEFAULT_SHARE, s));
        vec_push(&cands, xfmt("./%s", s));
    }
    free(s);

    /* 去重后逐个尝试 */
    Vec uniq; vec_init(&uniq);
    for (int i = 0; i < cands.n; i++) {
        int dup = 0;
        for (int j = 0; j < uniq.n; j++)
            if (!strcmp((char *)uniq.d[j], (char *)cands.d[i])) { dup = 1; break; }
        if (!dup) vec_push(&uniq, cands.d[i]);
        else free(cands.d[i]);
    }
    vec_free(&cands);

    char *hit = NULL;
    for (int i = 0; i < uniq.n; i++) {
        char *c = (char *)uniq.d[i];
        if (tried) vec_push(tried, xstrdup(c));
        if (path_is_file(c)) { hit = path_abs(c); break; }
    }
    for (int i = 0; i < uniq.n; i++) free(uniq.d[i]);
    vec_free(&uniq);
    return hit;
}

static Table *exec_module_src(const char *src) {
    Vec toks; vec_init(&toks);
    lex_src(src, &toks);
    P ps; ps.ts = &toks; ps.p = 0;
    Node *prog = parse_program(&ps);

    /* export 白名单：只要出现一条 export，就只导出被标注的名字 */
    HM names; hm_init(&names, 16);
    int filtered = 0;
    for (int i = 0; i < prog->kids.n; i++) {
        Node *st = (Node *)prog->kids.d[i];
        if (st->t == S_EXPORT && st->s && *st->s) { hm_put(&names, st->s, (void *)1); filtered = 1; }
    }

    Env *menv = env_new(g_root);
    Env *saved_top = g_top_env;
    g_top_env = menv;
    env_define(menv, "__name", v_str(path_base(g_current_file ? g_current_file : "")));
    env_define(menv, "__path", v_str(g_current_file ? g_current_file : ""));

    exec_block(prog, menv);
    g_sig = 0;
    if (g_ret) { v_unref(g_ret); g_ret = NULL; }
    g_top_env = saved_top;

    Table *ex = tab_new();
    for (int bi = 0; bi < menv->vars.nb; bi++) {
        for (HME *e = menv->vars.b[bi]; e; e = e->next) {
            if (!strcmp(e->key, "__name") || !strcmp(e->key, "__path")) continue;
            if (filtered && !hm_has(&names, e->key)) continue;
            tab_set_s(ex, e->key, (Value *)e->val);
        }
    }
    hm_free(&names, NULL);
    env_unref(menv);
    return ex;
}

static Table *load_module(const char *spec) {
    Vec tried; vec_init(&tried);
    char *key = resolve_module_path(spec, &tried);
    if (!key) {
        SB sb; sb_init(&sb);
        sb_str(&sb, "找不到模块: ");
        sb_str(&sb, spec);
        sb_str(&sb, "\n        已尝试：");
        for (int i = 0; i < tried.n; i++) { sb_str(&sb, "\n        - "); sb_str(&sb, (char *)tried.d[i]); }
        for (int i = 0; i < tried.n; i++) free(tried.d[i]);
        vec_free(&tried);
        zerr("%s", sb_take(&sb));
    }
    for (int i = 0; i < tried.n; i++) free(tried.d[i]);
    vec_free(&tried);

    Module *m = (Module *)hm_get(&g_modules, key);
    if (m) { free(key); return tab_ref(m->exports); }

    for (int i = 0; i < g_loading.n; i++) {
        if (!strcmp((char *)g_loading.d[i], key)) {
            SB sb; sb_init(&sb);
            sb_str(&sb, "循环导入: ");
            for (int j = i; j < g_loading.n; j++) {
                if (j > i) sb_str(&sb, " -> ");
                sb_str(&sb, path_base((char *)g_loading.d[j]));
            }
            sb_str(&sb, " -> ");
            sb_str(&sb, path_base(key));
            char *msg = sb_take(&sb);
            zerr("%s", msg);
        }
    }

    char *src = read_file_all(key);
    if (!src) { free(key); zerr("无法打开模块: %s", spec); }

    vec_push(&g_loading, xstrdup(key));
    char *saved_file = g_current_file;
    g_current_file = xstrdup(key);

    Table *ex = NULL;
    Guard g;
    if (GUARD_TRY(g) == 0) {
        ex = exec_module_src(src);
        guard_pop(&g);
    } else {
        guard_pop(&g);
        g_sig = 0;
        if (g_ret) { v_unref(g_ret); g_ret = NULL; }
        free(g_current_file);
        g_current_file = saved_file;
        free((char *)g_loading.d[g_loading.n - 1]);
        g_loading.n--;
        free(key);
        free(src);
        zreerr();
    }

    free(g_current_file);
    g_current_file = saved_file;
    free((char *)g_loading.d[g_loading.n - 1]);
    g_loading.n--;

    m = xmalloc(sizeof(Module));
    m->path = key;
    m->exports = tab_ref(ex);
    hm_put(&g_modules, key, m);
    vec_push(&g_module_paths, xstrdup(key));
    free(src);
    return ex;
}

/* ---------------- 运行 ---------------- */
static void run_source(const char *src, Env *env) {
    Vec toks; vec_init(&toks);
    lex_src(src, &toks);
    P ps; ps.ts = &toks; ps.p = 0;
    Node *prog = parse_program(&ps);
    exec_block(prog, env);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: zinc_ml <script.zml> [args...]\n");
        return 1;
    }
    vec_init(&g_argv);
    vec_init(&g_module_paths);
    vec_init(&g_loading);
    hm_init(&g_modules, 64);
    for (int i = 1; i < argc; i++) vec_push(&g_argv, xstrdup(argv[i]));
    srand(42);

    char *src = read_file_all(argv[1]);
    if (!src) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }

    install_builtins();
    run_source(PRELUDE, g_root);

    /* 主脚本跑在 root 的子环境里：native / PRELUDE 全局可见，
       但主脚本的顶层 local 不会泄漏给被 import 的模块 */
    Env *mainenv = env_new(g_root);
    g_top_env = mainenv;
    g_current_file = path_abs(argv[1]);
    run_source(src, mainenv);

    fflush(stdout);
    return 0;
}
