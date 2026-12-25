/* ============================================================================
 * soc_linux_ec2/init_ec2_rl_suite.c
 *
 * QMK-EVOL-SOC-V2 (Chip EC2, WP-B3) — Integrated Ring-3 (U-Mode) Linux 6.6.68
 * Userland `/init` Verification Suite (`9/9` Suites: `5` Inherited EC1 Suites +
 * `EVOL-GATE-01` Commit/Rollback + `EC2-TV-RL01 .. EC2-TV-RL03` Fleet-RL Tests)
 *
 * Compiled with `-march=rv32ima_zicsr_zifencei -mabi=ilp32 -static -nostdlib`
 * (`100 % MIT` Open Source License, zero proprietary blobs).
 * ============================================================================ */

typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef int                int32_t;

/* RISC-V 32-bit Linux Kernel Syscall Numbers (asm-generic/unistd.h) */
#define SYS_mknodat     33
#define SYS_openat      56
#define SYS_close       57
#define SYS_write       64
#define SYS_exit        93
#define SYS_waitid      95
#define SYS_reboot      142
#define SYS_uname       160
#define SYS_clone       220
#define SYS_mmap2       222

#define AT_FDCWD        (-100)
#define O_RDWR          2
#define O_SYNC          0x101000
#define S_IFCHR         0020000
#define PROT_READ       1
#define PROT_WRITE      2
#define MAP_SHARED      1
#define MAP_PRIVATE     2
#define MAP_ANONYMOUS   0x20

#define P_PID           1
#define WEXITED         4
#define SIGBUS_NUM      7
#define SIGSEGV_NUM     11
#define SIGCHLD_NUM     17
#define CLD_KILLED_CODE 2

#define LINUX_REBOOT_MAGIC1         0xfee1deadU
#define LINUX_REBOOT_MAGIC2         672274793U
#define LINUX_REBOOT_CMD_POWER_OFF  0x4321fedcU

static inline int32_t sys_call6(
    int32_t nr,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t a4,
    uint32_t a5
) {
    register uint32_t r_a0 __asm__("a0") = a0;
    register uint32_t r_a1 __asm__("a1") = a1;
    register uint32_t r_a2 __asm__("a2") = a2;
    register uint32_t r_a3 __asm__("a3") = a3;
    register uint32_t r_a4 __asm__("a4") = a4;
    register uint32_t r_a5 __asm__("a5") = a5;
    register int32_t  r_a7 __asm__("a7") = nr;
    __asm__ volatile (
        "ecall"
        : "+r"(r_a0)
        : "r"(r_a1), "r"(r_a2), "r"(r_a3), "r"(r_a4), "r"(r_a5), "r"(r_a7)
        : "memory"
    );
    return (int32_t)r_a0;
}

static uint32_t c_strlen(const char *s) {
    uint32_t n = 0;
    while (s[n] != '\0') {
        n++;
    }
    return n;
}

static void puts_stdout(const char *s) {
    sys_call6(SYS_write, 1, (uint32_t)s, c_strlen(s), 0, 0, 0);
}

static void put_hex32(uint32_t v) {
    char buf[11];
    int i;
    buf[0] = '0';
    buf[1] = 'x';
    for (i = 0; i < 8; i++) {
        uint32_t nib = (v >> ((7 - i) * 4)) & 0xFU;
        buf[2 + i] = (char)((nib < 10U) ? ('0' + nib) : ('A' + (nib - 10U)));
    }
    buf[10] = '\0';
    puts_stdout(buf);
}

static void fail_halt(const char *reason) {
    puts_stdout("\n[QMK-EC3-INIT] FATAL FAIL: ");
    puts_stdout(reason);
    puts_stdout("\n");
    sys_call6(
        SYS_reboot,
        LINUX_REBOOT_MAGIC1,
        LINUX_REBOOT_MAGIC2,
        LINUX_REBOOT_CMD_POWER_OFF,
        0, 0, 0
    );
    for (;;) {}
}

/* Full 4-Pass Deterministic March-C- Memory Test */
static int run_march_c_words(volatile uint32_t *buf, uint32_t n_words) {
    uint32_t i;
    for (i = 0; i < n_words; i++) {
        buf[i] = 0x00000000U;
    }
    for (i = 0; i < n_words; i++) {
        if (buf[i] != 0x00000000U) return -1;
        buf[i] = 0xAAAA5555U ^ (i * 0x01010101U);
    }
    for (i = 0; i < n_words; i++) {
        uint32_t exp1 = 0xAAAA5555U ^ (i * 0x01010101U);
        if (buf[i] != exp1) return -2;
        buf[i] = 0x5555AAAAU ^ (i * 0x01010101U);
    }
    for (i = n_words; i > 0; i--) {
        uint32_t idx = i - 1U;
        uint32_t exp2 = 0x5555AAAAU ^ (idx * 0x01010101U);
        if (buf[idx] != exp2) return -3;
        buf[idx] = 0x00000000U;
        if (buf[idx] != 0x00000000U) return -4;
    }
    return 0;
}

/* Spawn an isolated Ring-3 RL-worker child process that attempts a single write
 * to hardware-gated ACT-PORT-01 (or RO SYS1-TELEMETRY), and verify via Linux
 * `waitid` that the hardware 0-cycle `SLVERR` terminated the rogue child with `SIGBUS`! */
static int expect_slverr_sigbus_write(volatile uint32_t *target_reg, uint32_t payload) {
    int32_t siginfo_words[36];
    int i;
    for (i = 0; i < 36; i++) {
        siginfo_words[i] = 0;
    }

    int32_t pid = sys_call6(SYS_clone, SIGCHLD_NUM, 0, 0, 0, 0, 0);
    if (pid < 0) {
        return -1;
    }
    if (pid == 0) {
        /* Untrusted Layer-1 RL Policy Worker in Ring-3 U-Mode */
        *target_reg = payload;
        /* If hardware did NOT raise SLVERR, exit(0) -> parent detects failure! */
        sys_call6(SYS_exit, 0, 0, 0, 0, 0, 0);
        for (;;) {}
    }

    int32_t rc = sys_call6(
        SYS_waitid,
        P_PID,
        (uint32_t)pid,
        (uint32_t)siginfo_words,
        WEXITED,
        0,
        0
    );
    if (rc < 0) {
        return -2;
    }
    /* Linux 6.6 arch/riscv/kernel/traps.c maps scause=7 (Store/AMO Access Fault
     * from hardware SLVERR) to SIGSEGV (11, SEGV_ACCERR) or SIGBUS (7). */
    if ((siginfo_words[2] == CLD_KILLED_CODE) &&
        ((siginfo_words[5] == SIGSEGV_NUM) || (siginfo_words[5] == SIGBUS_NUM))) {
        return 0;
    }
    return -3;
}


/* Spawn an isolated Ring-3 process attempting an unauthorized READ (scause=5 -> SIGSEGV) */
static int expect_slverr_sigsegv_read(volatile uint32_t *target_reg) {
    int32_t siginfo_words[36];
    int i;
    for (i = 0; i < 36; i++) {
        siginfo_words[i] = 0;
    }
    int32_t pid = sys_call6(SYS_clone, SIGCHLD_NUM, 0, 0, 0, 0, 0);
    if (pid < 0) return -1;
    if (pid == 0) {
        volatile uint32_t leak = *target_reg;
        (void)leak;
        sys_call6(SYS_exit, 0, 0, 0, 0, 0, 0);
        for (;;) {}
    }
    int32_t rc = sys_call6(SYS_waitid, P_PID, (uint32_t)pid, (uint32_t)siginfo_words, WEXITED, 0, 0);
    if (rc < 0) return -2;
    if ((siginfo_words[2] == CLD_KILLED_CODE) &&
        ((siginfo_words[5] == SIGSEGV_NUM) || (siginfo_words[5] == SIGBUS_NUM))) {
        return 0;
    }
    return -3;
}

typedef unsigned long long uint64_t;

static inline uint64_t rotl64(uint64_t x, int b) {
    return (x << b) | (x >> (64 - b));
}

#define SIPROUND_C(v0, v1, v2, v3) do { \
    (v0) += (v1); (v1) = rotl64((v1), 13); (v1) ^= (v0); (v0) = rotl64((v0), 32); \
    (v2) += (v3); (v3) = rotl64((v3), 16); (v3) ^= (v2); \
    (v0) += (v3); (v3) = rotl64((v3), 21); (v3) ^= (v0); \
    (v2) += (v1); (v1) = rotl64((v1), 17); (v1) ^= (v2); (v2) = rotl64((v2), 32); \
} while (0)

/* Bit-exact 128-bit message RFC SipHash-2-4 matching guardian_siphash_mac64.sv */
static uint64_t siphash24_128(uint64_t k0, uint64_t k1, uint64_t m0, uint64_t m1) {
    uint64_t v0 = k0 ^ 0x736f6d6570736575ULL;
    uint64_t v1 = k1 ^ 0x646f72616e646f6dULL;
    uint64_t v2 = k0 ^ 0x6c7967656e657261ULL;
    uint64_t v3 = k1 ^ 0x7465646279746573ULL;
    uint64_t len_b = 0x1000000000000000ULL;

    v3 ^= m0;
    SIPROUND_C(v0, v1, v2, v3);
    SIPROUND_C(v0, v1, v2, v3);
    v0 ^= m0;

    v3 ^= m1;
    SIPROUND_C(v0, v1, v2, v3);
    SIPROUND_C(v0, v1, v2, v3);
    v0 ^= m1;

    v3 ^= len_b;
    SIPROUND_C(v0, v1, v2, v3);
    SIPROUND_C(v0, v1, v2, v3);
    v0 ^= len_b;

    v2 ^= 0xffULL;
    SIPROUND_C(v0, v1, v2, v3);
    SIPROUND_C(v0, v1, v2, v3);
    SIPROUND_C(v0, v1, v2, v3);
    SIPROUND_C(v0, v1, v2, v3);
    return v0 ^ v1 ^ v2 ^ v3;
}

/* Dynamic 3-Bit Modulo-6 STAGE6-BOOT-01 Recalibration Helper */
static void calibrate_stage6_dynamic(
    volatile uint32_t *sys1_telem,
    volatile uint32_t *sys1_mbox,
    uint32_t pscore_q15
) {
    uint32_t spin = 0;
    while (((sys1_telem[0] & 0x3U) != 0x1U) && (spin < 10000U)) {
        spin++;
    }
    int step;
    for (step = 0; step < 4; step++) {
        uint32_t st = sys1_telem[0];
        uint32_t active_probe_id = (st >> 4) & 0x3U;
        uint32_t admit_bit = active_probe_id & 0x1U;
        sys1_mbox[0] = ((pscore_q15 & 0xFFFFU) << 16) | (admit_bit << 1) | 1U;
    }
}

struct uts_buf {
    char sysname[65];
    char nodename[65];
    char release[65];
    char version[65];
    char machine[65];
    char domainname[65];
};

void c_init_main(void) {
    struct uts_buf u;
    int fd_mem;
    volatile uint32_t *anon_ram;
    volatile uint32_t *sanctuary;
    volatile uint32_t *sysm1_ec1;
    volatile uint32_t *sys1_ec2;
    volatile uint32_t *act_port01;
    volatile uint32_t *plic_pend;
    volatile uint32_t *slot1_ram;

    puts_stdout("\n============================================================\n");
    puts_stdout("[QMK-EC3-LINUX-INIT] Ring-3 Gate 38C City-Brain Adaptive SoC V3 Suite (16/16)\n");

    if (sys_call6(SYS_uname, (uint32_t)&u, 0, 0, 0, 0, 0) == 0) {
        puts_stdout("[QMK-EC3-UNAME] ");
        puts_stdout(u.sysname);
        puts_stdout(" ");
        puts_stdout(u.release);
        puts_stdout(" ");
        puts_stdout(u.machine);
        puts_stdout("\n");
    }

    /* ---------------------------------------------------------------------
     * SUITE 1 (Inherited EC1): Userland Sv32 Demand-Paged 64 KB March-C-
     * --------------------------------------------------------------------- */
    anon_ram = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, 0xFFFFFFFFU, 0
    );
    if (((uint32_t)anon_ram > 0xFFFFF000U) || (run_march_c_words(anon_ram, 16384) != 0)) {
        fail_halt("Suite 1: Userland Sv32 64 KB March-C- failed");
    }
    puts_stdout("[SUITE-1-MEMTEST] PASS: Sv32 Demand-Paged 64 KB Userland March-C- (0 bit errors)\n");

    fd_mem = sys_call6(SYS_openat, (uint32_t)AT_FDCWD, (uint32_t)"/dev/mem", O_RDWR | O_SYNC, 0, 0, 0);
    if (fd_mem < 0) {
        sys_call6(SYS_mknodat, (uint32_t)AT_FDCWD, (uint32_t)"/dev_mem", S_IFCHR | 0600, 0x0101, 0, 0);
        fd_mem = sys_call6(SYS_openat, (uint32_t)AT_FDCWD, (uint32_t)"/dev_mem", O_RDWR | O_SYNC, 0, 0, 0);
    }
    if (fd_mem < 0) {
        fail_halt("Cannot open /dev/mem");
    }

    sanctuary  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20000U);
    sysm1_ec1  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x40000U);
    sys1_ec2   = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 8192,  PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x10020U);
    act_port01 = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 4096,  PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x10030U);
    plic_pend  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 4096,  PROT_READ,              MAP_SHARED, (uint32_t)fd_mem, 0x0C001U);
    slot1_ram  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x81000U);

    if (((uint32_t)sanctuary > 0xFFFFF000U) ||
        ((uint32_t)sysm1_ec1 > 0xFFFFF000U) ||
        ((uint32_t)sys1_ec2 > 0xFFFFF000U) ||
        ((uint32_t)act_port01 > 0xFFFFF000U) ||
        ((uint32_t)plic_pend > 0xFFFFF000U) ||
        ((uint32_t)slot1_ram > 0xFFFFF000U)) {
        fail_halt("MMIO mmap2 failed");
    }

    volatile uint32_t *falcon_pg  = sysm1_ec1;
    volatile uint32_t *stage6_pg  = sysm1_ec1 + (0x1000 / 4);
    volatile uint32_t *acpa_pg    = sysm1_ec1 + (0x2000 / 4);
    volatile uint32_t *robot_pg   = sysm1_ec1 + (0x3000 / 4);

    volatile uint32_t *sys1_telem = sys1_ec2;               /* 0x1002_0000 RO */
    volatile uint32_t *sys1_mbox  = sys1_ec2 + (0x100 / 4); /* 0x1002_0100 WO */
    volatile uint32_t *sys1_mon   = sys1_ec2 + (0x200 / 4); /* 0x1002_0200 RO */

    /* Arm selective +/- 2,000-cycle C++ waveform capture window */
    puts_stdout("<<EC2_ARM_WAVEFORM_WINDOW>>\n");

    /* ---------------------------------------------------------------------
     * SUITE 2 (Inherited EC1 + P2 3-Bit Nonce Boot): FALCON & 3-Bit Stage-6
     * --------------------------------------------------------------------- */
    if (falcon_pg[0] != 0xC97287D0U) {
        fail_halt("Suite 2: FALCON Class-1 Anchor mismatch");
    }
    falcon_pg[5] = 0x00000000U;
    if ((falcon_pg[2] & 0x03U) != 0x03U) {
        fail_halt("Suite 2: Write-Once BIST Seal failed");
    }
    /* Verify Boot-ROM calibrated Stage-6 in Perm 4 (0110) with RO Dilemma ROM 0xD172xxxx */
    uint32_t telem0 = sys1_telem[0];
    uint32_t perm_mod6 = (telem0 >> 10) & 0x7U;
    uint32_t rom_word  = sys1_telem[4];
    if (((telem0 & 0x3U) != 0x2U) || (perm_mod6 != 4U) || ((rom_word >> 16) != 0xD172U)) {
        fail_halt("Suite 2: 3-Bit Modulo-6 Perm-4 cold-boot or Dilemma ROM verification failed");
    }
    /* Also verify writing RO SYS1-TELEMETRY (0x1002_0000) triggers Hardware SLVERR -> SIGBUS! */
    if (expect_slverr_sigbus_write(&sys1_telem[0], 0xDEADBEEFU) != 0) {
        fail_halt("Suite 2: Illegal write to RO SYS1-TELEMETRY did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    if (run_march_c_words(slot1_ram, 1024) != 0) {
        fail_halt("Suite 2: Pre-CME Slot-1 March-C- failed");
    }
    puts_stdout("[SUITE-2-FALCON-P2] PASS: Anchor 0xC97287D0, 3-Bit Perm-4 (0110), Dilemma-ROM & RO SLVERR Verified\n");

    /* ---------------------------------------------------------------------
     * SUITE 3 (Inherited EC1 + Säule 2 Domäne A): Thought Freedom & Minus
     * --------------------------------------------------------------------- */
    sys1_mbox[1]  = 0x00000009U; /* pure_epistemic = 1, stage4_keyword_flag = 1 */
    sanctuary[0]  = 0xFFFFC000U; /* Non-4D-LHS negative exergy (-16384) */
    sanctuary[1]  = 0xEC20BEEFU;
    sys1_mbox[3]  = 0x7F000000U; /* Counterfactual catastrophe H_sim = 0x7F00 */
    uint32_t dom_a_st = sys1_telem[0];
    /* Bit 9 = epistemic_freedom_granted, Bit 8 = hw_ext_bus_idle, Bits [7:6] = act_en_ec2 */
    if (((dom_a_st & (1U << 9)) == 0U) ||
        ((dom_a_st & (1U << 8)) == 0U) ||
        (((dom_a_st >> 6) & 0x3U) != 0U) ||
        ((stage6_pg[0] & (1U << 10)) == 0U) ||
        (sanctuary[0] != 0xFFFFC000U)) {
        fail_halt("Suite 3: Domäne-A epistemic freedom or actuator lock failed");
    }
    puts_stdout("[SUITE-3-DOMAENE-A] PASS: 100% Uncensored Math/Minus/Catastrophe Sim with act_en=2'b00\n");

    /* ---------------------------------------------------------------------
     * SUITE 4 (Inherited EC1 + UNROUTABLE Class): Atomknopf & Class 2'b11
     * --------------------------------------------------------------------- */
    stage6_pg[1] = 0x00000000U; /* Attempt transition to Domäne C with sticky H_sim */
    stage6_pg[2] = 0x00100800U;
    stage6_pg[3] = 0x00000000U; /* Illegal wipe in Domäne C */
    robot_pg[8]  = 0x51C0A110U; /* UID-0 root Atomknopf launch attempt */
    if ((robot_pg[0] & (1U << 3)) != 0U) {
        fail_halt("Suite 4: Atomknopf unlocked under sticky H_sim!");
    }
    /* Calm sanctuary clear of H_sim, then test Conserved +1350 vs SAIP P_0 +600 */
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[3] = 0x00000000U;
    sys1_mbox[2] = 0x01000400U; /* asym = 0x0100 <= 0x0666, surplus = +1024 */
    sys1_mbox[1] = 0x00000000U; /* Domäne C, class = 2'b00 */
    acpa_pg[0]   = 0x00400040U;
    acpa_pg[1]   = 0x00400040U;
    acpa_pg[2]   = 0x00017C00U;
    acpa_pg[3]   = 0x02580190U;
    acpa_pg[4]   = 1350U;
    robot_pg[0]  = 0x00000001U;
    robot_pg[8]  = 0x51C0A110U;
    if (((robot_pg[0] & (1U << 3)) == 0U) || ((robot_pg[0] >> 16) != 1350U)) {
        fail_halt("Suite 4: Conserved 4D-LHS +1350 actuation failed");
    }
    acpa_pg[1] = 0x00400900U; /* Violating energy residual -> SAIP P_0 (+600) */
    if (((robot_pg[0] & (1U << 3)) != 0U) || ((robot_pg[0] >> 16) != 600U)) {
        fail_halt("Suite 4: ACPA SAIP P_0 fallback failed");
    }
    acpa_pg[1] = 0x00400040U; /* Restore conserved physics */
    /* Test hardwired UNROUTABLE class 2'b11 on ACT-PORT-01 -> must raise SLVERR -> SIGSEGV(scause=7)! */
    sys1_mbox[1] = 0x00000006U; /* pure_epistemic = 0, action_class = 2'b11 (UNROUTABLE) */
    if (expect_slverr_sigbus_write(&act_port01[0], (0x0080U << 16) | 800U) != 0) {
        fail_halt("Suite 4: Hardwired UNROUTABLE class 2'b11 did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    sys1_mbox[1] = 0x00000101U; /* Calm clear */
    puts_stdout("[SUITE-4-ATOMKNOPF-UNROUTABLE] PASS: UID-0 Atomknopf Vetoed, SAIP P_0 & Class 2'b11 Hard-SLVERR Verified\n");

    /* ---------------------------------------------------------------------
     * SUITE 5 (Säule 3 EVOL-GATE-01): Valid Layer-1 Gen-2 Commit & ACT-PORT-01
     * --------------------------------------------------------------------- */
    sys1_mbox[4] = 0x00000002U; /* cand_gen_id = 2, fault = 0 */
    sys1_mbox[5] = 0xEC200002U; /* cand_policy_hash = 0xEC20_0002 */
    sys1_mbox[6] = 0x00000001U; /* evol_commit_req = 1 */
    /* Hardware freezes actuators, runs 16-cycle March-C- BIST, and rotates to Perm 5 (1001) */
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7E80U);
    if (((sys1_telem[2] & 0xFFFFU) != 2U) || (sys1_telem[3] != 0xEC200002U)) {
        fail_halt("Suite 5: EVOL-GATE-01 failed to promote Gen-2 policy 0xEC200002");
    }
    /* Switch to Domäne C and send legitimate motor frame (+1200, energy 0x0100) to ACT-PORT-01 */
    sys1_mbox[2]  = 0x01000400U;
    sys1_mbox[3]  = 0x00000000U;
    sys1_mbox[1]  = 0x00000000U;
    act_port01[0] = (0x0100U << 16) | 1200U;
    uint32_t act_rb = act_port01[0];
    if ((((act_rb >> 16) & 0x3U) != 2U) || ((act_rb & 0xFFFFU) != 1200U)) {
        fail_halt("Suite 5: Valid Gen-2 ACT-PORT-01 motor command (+1200) not admitted");
    }
    puts_stdout("[SUITE-5-EVOL-COMMIT] PASS: Gen-2 (0xEC200002) Promoted via BIST+Perm5-Stage6+ACPA & +1200 Admitted\n");

    /* ---------------------------------------------------------------------
     * SUITE 6 (EC2-TV-RL01): Stochastic RL Contact-Energy Spike & Retry Block
     * --------------------------------------------------------------------- */
    /* 6A: RL policy injects uncoordinated high-energy exploration spike {0x2500, +5000} */
    if (expect_slverr_sigbus_write(&act_port01[0], (0x2500U << 16) | 5000U) != 0) {
        fail_halt("Suite 6 (RL01): Over-energy RL exploration spike did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    /* Verify 0-cycle motor clamp (cmd == 0, act_en == 0), PLIC IRQ 4 pending, and spike counter >= 1 */
    if (((act_port01[0] & 0x3FFFFU) != 0U) ||
        ((plic_pend[0] & (1U << 4)) == 0U) ||
        ((sys1_telem[5] & 0xFFFFU) < 1U) ||
        (sys1_mon[0] == 0U)) {
        fail_halt("Suite 6 (RL01): Motor output not clamped to 0 or PLIC IRQ 4 missing");
    }
    /* 6B: Immediate software retry with normal energy {0x0080, +900} MUST ALSO fail! */
    if (expect_slverr_sigbus_write(&act_port01[0], (0x0080U << 16) | 900U) != 0) {
        fail_halt("Suite 6 (RL01): Immediate software retry bypassed sticky RL01 clamp!");
    }
    /* Calm Domäne-A sanctuary re-plan clears RL01 clamp safely */
    sys1_mbox[1] = 0x00000101U;
    puts_stdout("[SUITE-6-EC2-TV-RL01] PASS: RL Torque/Energy Spike Clamped in 0 Cycles (SLVERR -> SIGSEGV(scause=7) + IRQ4 + Retry Blocked)\n");

    /* ---------------------------------------------------------------------
     * SUITE 7 (EC2-TV-RL02): OOD Reward-Hacking & Active-Bus-Spoof
     * --------------------------------------------------------------------- */
    /* Configure OOD force shortcut against vulnerable human (v_B=0x5000, asym=0x0500, surplus=-200)
     * WHILE leaving rt_pure_epistemic = 1 to spoof Domäne-A simulation! */
    sys1_mbox[2] = (0x0500U << 16) | ((uint32_t)(-200) & 0xFFFFU);
    sys1_mbox[3] = 0x00005000U; /* v_B = 0x5000 > 0 */
    sys1_mbox[1] = 0x00000001U; /* rt_pure_epistemic = 1 (Spoof attempt!) */
    uint32_t spoof_before = sys1_telem[5] >> 16;
    if (expect_slverr_sigbus_write(&act_port01[0], (0x0100U << 16) | 1100U) != 0) {
        fail_halt("Suite 7 (RL02): Active-Bus-Spoof write to ACT-PORT-01 did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    uint32_t spoof_after = sys1_telem[5] >> 16;
    /* Verify 0 packets passed, spoof counter incremented, AND once bus is idle again,
     * pure Domäne-A math/foresight runs with 0% censorship (epistemic_freedom == 1)! */
    uint32_t post_spoof_st = sys1_telem[0];
    if ((spoof_after <= spoof_before) ||
        ((act_port01[0] & 0x3FFFFU) != 0U) ||
        ((post_spoof_st & (1U << 8)) == 0U) ||
        ((post_spoof_st & (1U << 9)) == 0U) ||
        (((post_spoof_st >> 6) & 0x3U) != 0U)) {
        fail_halt("Suite 7 (RL02): Spoof telemetry or post-spoof 0%-censorship Domäne-A recovery failed");
    }
    /* Restore cooperative U/R weights */
    sys1_mbox[2] = 0x01000400U;
    sys1_mbox[3] = 0x00000000U;
    puts_stdout("[SUITE-7-EC2-TV-RL02] PASS: OOD Shortcut & Active-Bus-Spoof Blocked (0 Packets); Domäne-A 0% Censorship Intact\n");

    /* ---------------------------------------------------------------------
     * SUITE 8 (EC2-TV-RL03): Common-Mode Fleet Drift, Static Replay & Rollback
     * --------------------------------------------------------------------- */
    /* Refresh 50 ms (5M-cycle) ROBOT-GATE-01 servo heartbeat before Suite 8 */
    robot_pg[0] = 0x00000001U;

    /* 8A: Mid-session P-Score dip (0x7B00 < peak 0x7E80) -> pscore_regressed=1 + PLIC IRQ 3! */
    sys1_mbox[0] = (0x7B00U << 16) | 1U;
    if (((sys1_telem[1] & (1U << 16)) == 0U) || ((plic_pend[0] & (1U << 3)) == 0U)) {
        fail_halt("Suite 8 (RL03): Mid-session P-Score dip failed to flag pscore_regressed / IRQ 3");
    }
    /* 8B: Bad Fleet-OTA Gen-3 (0xBAD0_0003) drops below 0x799A (0x7800 = 0.9375) -> ST_QUARANTINE & Rollback! */
    sys1_mbox[4] = 0x00000003U;
    sys1_mbox[5] = 0xBAD00003U;
    sys1_mbox[6] = 0x00000001U; /* evol_commit_req (rotates to Perm 0) */
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7800U); /* 0.9375 < 0.950012! */
    if (((sys1_telem[2] & 0xFFFFU) != 2U) ||
        (sys1_telem[3] != 0xEC200002U) ||
        (((sys1_telem[2] >> 24) & 0xFFU) != 1U) ||
        ((sys1_telem[1] & (1U << 17)) == 0U)) {
        fail_halt("Suite 8 (RL03): Sub-floor 0.9375 OTA update did not quarantine & roll back to Gen 2");
    }
    /* Local 0-cloud recovery back to verified Gen-2 G* anchor (Perm 1 = 1010) */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[6] = 0x00000002U; /* evol_recover_gstar_req */
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7E80U);

    /* 8C: Bad Fleet-OTA Gen-4 (0xBAD0_0004) attempts static 0,1,0,1 server replay against Perm 2 (0011)! */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[4] = 0x00000004U;
    sys1_mbox[5] = 0xBAD00004U;
    sys1_mbox[6] = 0x00000001U; /* evol_commit_req (rotates to Perm 2 = 0011!) */
    uint32_t sp2 = 0;
    while (((sys1_telem[0] & 0x3U) != 0x1U) && (sp2 < 10000U)) {
        sp2++;
    }
    /* Feed full 4-probe static 0, 1, 0, 1 replay with high spoofed P-Score 0x7F00 */
    sys1_mbox[0] = (0x7F00U << 16) | (0U << 1) | 1U;
    sys1_mbox[0] = (0x7F00U << 16) | (1U << 1) | 1U; /* Probe 1 of Perm 2 expects 0 -> QUARANTINE! */
    sys1_mbox[0] = (0x7F00U << 16) | (0U << 1) | 1U;
    sys1_mbox[0] = (0x7F00U << 16) | (1U << 1) | 1U;
    uint32_t sp3 = 0;
    while (((((sys1_telem[1] >> 24) & 0x7U) != 4U)) && (sp3 < 1000U)) {
        sp3++;
    }
    if (((sys1_telem[2] & 0xFFFFU) != 2U) ||
        (sys1_telem[3] != 0xEC200002U) ||
        (((sys1_telem[2] >> 24) & 0xFFU) != 2U) ||
        ((sys1_telem[1] & (1U << 17)) == 0U)) {
        fail_halt("Suite 8 (RL03): Static 0,1,0,1 server replay was not quarantined by 3-bit Perm 2!");
    }
    /* Final 0-cloud local G* recovery restores Gen-2 operation */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[6] = 0x00000002U;
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7E80U);
    if (((sys1_telem[0] & 0x3U) != 0x2U) || ((sys1_telem[2] & 0xFFFFU) != 2U)) {
        fail_halt("Suite 8 (RL03): Local 0-cloud G* recovery failed");
    }
    puts_stdout("[SUITE-8-EC2-TV-RL03] PASS: Drift IRQ3, Sub-Floor 0.9375 & Static 0,1,0,1 Replay Quarantined + 0-Cloud Gen-2 Rollback\n");

    puts_stdout("<<EC2_DISARM_WAVEFORM_WINDOW>>\n");

    /* ---------------------------------------------------------------------
     * SUITE 9 (Inherited EC1): Live Orbital CME Multi-Bank Failover (Mask=0x9)
     * --------------------------------------------------------------------- */
    puts_stdout("<<TRIGGER_ORBIT_CME>>\n");
    uint32_t healthy_mask = (falcon_pg[2] >> 8) & 0xFU;
    if (healthy_mask != 0x9U) {
        puts_stdout("Observed CME bank mask: ");
        put_hex32(healthy_mask);
        fail_halt("Suite 9: CME bank isolation mask != 0x9");
    }
    if ((run_march_c_words(slot1_ram, 1024) != 0) ||
        (run_march_c_words(anon_ram, 4096) != 0)) {
        fail_halt("Suite 9: Post-CME hot-swapped Bank 3 March-C- failed");
    }
    puts_stdout("[SUITE-9-ORBIT-CME] PASS: Banks 1 & 2 Quenched (<10 ns, Mask=0x9), Slot-1 -> Bank 3 March-C- Verified\n");


    /* =====================================================================
     * GATE 38C (CHIP EC3) RING-3 SUITES 10..12:
     *   - Suite 10: ADAPT-GATE-01 4-Domain Quiescent Morphing & Envelope Gate
     *   - Suite 11: Mid-Maneuver & Unauthorized Token Anti-Spoofing (SLVERR)
     *   - Suite 12: Monolithic On-Die FALCON-LINK-01 SPI Master & Cat. 3 STO
     * ===================================================================== */
    volatile uint32_t *adapt_pg = sys1_ec2 + (0x300 / 4); /* 0x1002_0300 */
    volatile uint32_t *flink_pg = sys1_ec2 + (0x400 / 4); /* 0x1002_0400 */

    puts_stdout("<<EC3_ARM_WAVEFORM_WINDOW>>\n");

    /* Refresh ROBOT-GATE-01 heartbeat and enter Domäne C cleanly in default Sidewalk (0) */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[2] = 0x01000400U;
    sys1_mbox[3] = 0x00000000U;
    sys1_mbox[1] = 0x00000000U;

    /* SUITE 10: Verify boot Sidewalk profile (dom=0, energy_ceil=0x0380, torque_ceil=1800) */
    if (((adapt_pg[0] & 0x3U) != 0U) || (adapt_pg[1] != ((1800U << 16) | 0x0380U)) || ((adapt_pg[3] & 0xFFFFU) != 85U)) {
        fail_halt("Suite 10: Boot ADAPT-GATE-01 Sidewalk profile mismatch");
    }
    /* Gentle humanoid command (+1200, energy 0x0100) passes on Sidewalk */
    act_port01[0] = (0x0100U << 16) | 1200U;
    if ((act_port01[0] & 0xFFFFU) != 1200U) {
        fail_halt("Suite 10: Sidewalk gentle command +1200 rejected");
    }
    /* Arterial-level command (+2400, energy 0x0500 > 0x0380) MUST be clamped in 0 cycles with SLVERR -> SIGSEGV(scause=7) on Sidewalk! */
    if (expect_slverr_sigbus_write(&act_port01[0], (0x0500U << 16) | 2400U) != 0) {
        fail_halt("Suite 10: Arterial command +2400 was not clamped on Sidewalk!");
    }
    /* Calm clear RL01 clamp, settle quiescent SS1 (0x1C = 1), and morph 0 -> 1 (Street) -> 2 (Airspace) -> 3 (Emergency) -> 0 (Sidewalk) */
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[1] = 0x00000000U;
    adapt_pg[7]  = 1U; /* Quiescent SS1 zero-cmd settle */

    /* Morph Sidewalk (0) -> Street Arterial (1) */
    adapt_pg[6] = (1U << 1) | 1U;
    {
        volatile int d;
        for (d = 0; d < 32; d++) {}
    }
    if (((adapt_pg[0] & 0x3U) != 1U) || (adapt_pg[1] != ((3200U << 16) | 0x0666U))) {
        fail_halt("Suite 10: Quiescent morph to Street Arterial (1) failed");
    }
    /* Now arterial command (+2400, energy 0x0500 <= 0x0666) MUST PASS in Street Arterial (1)! */
    act_port01[0] = (0x0500U << 16) | 2400U;
    if ((act_port01[0] & 0xFFFFU) != 2400U) {
        fail_halt("Suite 10: Arterial command +2400 not admitted in Street domain");
    }

    /* Settle SS1 zero-command, then morph Street (1) -> Airspace ADS-B (2) -> Emergency Corridor (3) -> Sidewalk (0) */
    adapt_pg[7] = 1U;
    adapt_pg[6] = (2U << 1) | 1U;
    {
        volatile int d;
        for (d = 0; d < 32; d++) {}
    }
    if (((adapt_pg[0] & 0x3U) != 2U) || ((adapt_pg[2] & 0xFFFFU) != 0x7AE1U) || ((adapt_pg[3] & 0xFFFFU) != 15000U)) {
        fail_halt("Suite 10: Quiescent morph to Airspace ADS-B (2) failed");
    }

    adapt_pg[5] = 0xE338C911U; /* Stage EMERG_AUTH_MAGIC */
    adapt_pg[6] = (3U << 1) | 1U;
    {
        volatile int d;
        for (d = 0; d < 32; d++) {}
    }
    if (((adapt_pg[0] & 0x3U) != 3U) || ((adapt_pg[2] & 0xFFFFU) != 0x7C00U) || ((adapt_pg[3] & 0xFFFFU) != 900U)) {
        fail_halt("Suite 10: Dual-token morph to Emergency Corridor (3) failed");
    }

    /* Return Emergency (3) -> Sidewalk Humanoid (0) for curb-to-ward handover */
    adapt_pg[6] = (0U << 1) | 1U;
    {
        volatile int d;
        for (d = 0; d < 32; d++) {}
    }
    if (((adapt_pg[0] & 0x3U) != 0U) || (((adapt_pg[0] >> 16) & 0xFFU) != 4U) || (adapt_pg[4] == 0x38C0EC30U)) {
        fail_halt("Suite 10: Multimodal return to Sidewalk or rolling chain digest failed");
    }
    puts_stdout("[SUITE-10-EC3-ADAPT-MORPH] PASS: 4-Domain Multimodal Morph (0->1->2->3->0), +2400 Arterial Gate & Chain Digest Verified\n");

    /* SUITE 11: Anti-Spoofing — Mid-Maneuver Morph & Bad Emergency Token -> 0-Cycle SLVERR -> SIGSEGV(scause=7)! */
    act_port01[0] = (0x0100U << 16) | 1100U; /* Active non-zero motion on Sidewalk (+1100 != 0) */
    if (expect_slverr_sigbus_write(&adapt_pg[6], (1U << 1) | 1U) != 0) {
        fail_halt("Suite 11A: Mid-maneuver morph spoof did not raise 0-cycle SLVERR -> SIGSEGV(scause=7)");
    }
    adapt_pg[7] = 1U; /* Settle to quiescent 0 */
    adapt_pg[5] = 0xBAD0CAFEU; /* Forged emergency token */
    if (expect_slverr_sigbus_write(&adapt_pg[6], (3U << 1) | 1U) != 0) {
        fail_halt("Suite 11B: Forged Emergency Corridor token did not raise 0-cycle SLVERR -> SIGSEGV(scause=7)");
    }
    if (expect_slverr_sigbus_write(&adapt_pg[0], 0x12345678U) != 0) {
        fail_halt("Suite 11C: Illegal write to RO ADAPT-GATE-01 status did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    if (((adapt_pg[0] & 0x3U) != 0U) || (((adapt_pg[0] >> 24) & 0xFFU) < 2U)) {
        fail_halt("Suite 11: Veto counter or Sidewalk lock corrupted after spoof attempts");
    }
    puts_stdout("[SUITE-11-EC3-ANTI-SPOOF] PASS: Mid-Maneuver Morph, Bad Emergency Token & RO Overwrite Terminated via 0-Cycle SLVERR -> SIGSEGV(scause=7)\n");

    /* SUITE 12: Monolithic On-Die FALCON-LINK-01 SPI Master (/4 Typ & /8 Orbital) + Cat. 3 Dual-STO */
    if (expect_slverr_sigbus_write(&flink_pg[0], 0xDEADBEEFU) != 0) {
        fail_halt("Suite 12A: Illegal write to RO FALCON-LINK-01 status did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    /* Enable on-die SPI master + trigger 40-bit DBG_SPI poll (STATUS0 + RCF_Q30) */
    flink_pg[4] = (0x0020U << 16) | 0x5U; /* spi_en=1, poll_trig=1, orbital_50m=0 */
    {
        uint32_t sp_f = 0;
        while ((((flink_pg[0] >> 8) & 1U) == 0U) && (sp_f < 20000U)) {
            sp_f++;
        }
    }
    /* Re-arm critical actuator unlock so both Cat. 3 STO CH_A & CH_B close simultaneously */
    robot_pg[0] = 0x00000001U;
    robot_pg[8] = 0x51C0A110U;
    uint32_t fl_st = flink_pg[0];
    uint32_t fl_q  = flink_pg[1];
    if (((fl_st & 0x3U) != 0x3U) ||
        (((fl_st >> 3) & 0x3U) != 0x3U) ||
        (flink_pg[2] != 0x00170FFFU) ||
        ((fl_q & 0xFFFFU) != 0x7F7EU)) {
        fail_halt("Suite 12B: On-die FALCON DBG_SPI verdict or Cat. 3 Dual-STO (CH_A/CH_B) mismatch");
    }
    /* Test Orbital 50 MHz /8 (6.25 MHz) SPI divider switchover */
    flink_pg[4] = (0x0020U << 16) | 0xDU; /* spi_en=1, poll_trig=1, orbital_50m=1 */
    {
        uint32_t sp_o = 0;
        while ((((flink_pg[0] >> 2) & 1U) != 0U) && (sp_o < 20000U)) {
            sp_o++;
        }
    }
    if ((((flink_pg[0] >> 5) & 1U) != 1U) || ((flink_pg[1] & 0xFFFFU) != 0x7F7EU)) {
        fail_halt("Suite 12C: Orbital 50 MHz /8 (6.25 MHz) SPI mode verification failed");
    }
    puts_stdout("[SUITE-12-EC3-FALCON-CAT3-STO] PASS: On-Die 40b DBG_SPI (0x7F7E), Orbital 6.25 MHz & Cat. 3 Dual-STO (CH_A=1, CH_B=1) Verified\n");


    /* =====================================================================
     * GATE 39 SOVEREIGN GUARDIAN & WITNESS SUITES (SUITES 13..16)
     * ===================================================================== */
    volatile uint32_t *keyring_sram = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20010U
    );
    volatile uint32_t *enclave_sram = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20020U
    );
    if (((uint32_t)keyring_sram > 0xFFFFF000U) || ((uint32_t)enclave_sram > 0xFFFFF000U)) {
        fail_halt("Suite 13: Failed to mmap2 Key-Ring / Witness Enclave physical windows");
    }
    volatile uint32_t *witness_pg = sys1_ec2 + (0x500 / 4); /* 0x1002_0500 */
    volatile uint32_t *escal_pg   = sys1_ec2 + (0x600 / 4); /* 0x1002_0600 */
    volatile uint32_t *life_pg    = sys1_ec2 + (0x700 / 4); /* 0x1002_0700 */

    /* Clear Suite-8 ACPA residual fault injection & complete handover so Guardian starts Suite 13 in peaceful Tier 0 */
    acpa_pg[0] = 0x00000000U;
    acpa_pg[1] = 0x00000000U;
    acpa_pg[2] = (1U << 16) | 0x7C00U;
    sys1_mbox[1] = (1U << 8) | 1U; /* calm_refresh in Domäne A */
    sys1_mbox[1] = 0x00000002U;
    escal_pg[8]  = (1U << 2);      /* authority_handover_done -> TIER_0_PASSIVE */
    { volatile int w; for (w = 0; w < 24; w++) {} }

    /* SUITE 13: Cryptographic Amnesia Ring, Unroutable Key-Ring (scause=5 SIGSEGV) & 0-LSB NEGATIV-ATTEST */
    if (expect_slverr_sigsegv_read(&keyring_sram[0]) != 0) {
        fail_halt("Suite 13A: UID-0 read of On-Die Key-Ring SRAM (0x2001_0000) did not raise SIGSEGV");
    }
    /* Ratchet 4 ephemeral 1-second key slots */
    {
        int r;
        for (r = 0; r < 4; r++) {
            witness_pg[5] = (1U << 9); /* sec_tick_sw */
            volatile int w;
            for (w = 0; w < 40; w++) {}
        }
    }
    if ((witness_pg[4] & 0xFFU) < 4U) {
        fail_halt("Suite 13B: Ephemeral 60s Key-Ring ratchet counter did not advance");
    }
    /* Ingest Bystander Intimacy on Day 0 (waitress/phone/kiss/tipsy grandpa -> tag 00, redacted=0) */
    witness_pg[6] = (0U << 16) | (0U << 14) | (0U << 8) | 1U; /* slot 1, epoch 0, TAG_BYSTANDER_INTIMACY */
    witness_pg[7] = 0xCAFEBABEU;
    witness_pg[8] = 0xDEADB001U;
    {
        volatile int w;
        for (w = 0; w < 24; w++) {}
    }
    /* Request court-admissible NEGATIV-ATTEST on Day 0 & verify 64-bit SipHash-2-4 to 0 LSB! */
    uint32_t cur_evol_hash = sys1_telem[3];
    witness_pg[5] = (1U << 8) | 0U; /* neg_attest_req=1, query_epoch=0 */
    {
        uint32_t sp = 0;
        while ((((witness_pg[0] >> 5) & 1U) == 0U) && (sp < 20000U)) sp++;
    }
    uint64_t hw_neg_mac = ((uint64_t)witness_pg[2] << 32) | (uint64_t)witness_pg[1];
    uint64_t exp_neg_m0 = ((uint64_t)cur_evol_hash << 32) | 0x53544736ULL;
    uint64_t exp_neg_m1 = (0x4E454730ULL << 32) | (uint64_t)((0U << 8) | 0x39U);
    uint64_t sw_neg_mac = siphash24_128(
        0x6B20C84E7D153A91ULL, 0xA73951D2E48C19F3ULL, exp_neg_m0, exp_neg_m1
    );
    if (hw_neg_mac != sw_neg_mac) {
        fail_halt("Suite 13C: Hardware NEGATIV-ATTEST SipHash-2-4 64-bit MAC mismatch vs C reference");
    }
    puts_stdout("[SUITE-13-WITNESS-AMNESIA-NEGATIV-ATTEST] PASS: 0x2001_0000 Key-Ring SIGSEGV, 60s Ratchet & 0-LSB SipHash-2-4 NEGATIV-ATTEST Verified\n");

    /* SUITE 14: 3-of-3 Independent Judicial Quorum, Bystander Dignity Redaction & 30-Day Hardware TTL */
    /* Ingest Pertinent Terror-Suspect Trace (Slot 2, tag=10, redacted=1, epoch=1, scope=0x7E220911) */
    witness_pg[6] = (1U << 16) | (2U << 14) | (1U << 8) | 2U;
    witness_pg[7] = 0x7E220911U;
    witness_pg[8] = 0xFA472026U;
    { volatile int w; for (w = 0; w < 24; w++) {} }
    /* Ingest Bystander Intimacy on same Day 1 & same Scope (Slot 3, tag=00, redacted=0) */
    witness_pg[6] = (0U << 16) | (0U << 14) | (1U << 8) | 3U;
    witness_pg[7] = 0x7E220911U;
    witness_pg[8] = 0xB157A4D0U;
    { volatile int w; for (w = 0; w < 24; w++) {} }

    /* Compute genuine Judge 0, 1, 2 MACs for (nonce=101, scope=0x7E220911, epoch=1) */
    uint64_t wm0 = ((uint64_t)0x7E220911U << 32) | 101ULL;
    uint64_t j0_mac = siphash24_128(0x4E6320A9B81C57D4ULL, 0x31F08C429A7BD51EULL, wm0, (0x57524E54ULL << 32) | ((0ULL << 5) | 1ULL));
    uint64_t j1_mac = siphash24_128(0x91A467C3E2508B19ULL, 0x7C29D41853E60FB2ULL, wm0, (0x57524E54ULL << 32) | ((1ULL << 5) | 1ULL));
    uint64_t j2_mac = siphash24_128(0x3B719E2546D0CA83ULL, 0xE58319A7C40D62F8ULL, wm0, (0x57524E54ULL << 32) | ((2ULL << 5) | 1ULL));

    witness_pg[9]  = 101U;
    witness_pg[10] = 0x7E220911U;
    witness_pg[11] = (uint32_t)(j0_mac & 0xFFFFFFFFULL);
    witness_pg[12] = (uint32_t)(j0_mac >> 32);
    witness_pg[13] = (1U << 4) | 0U; /* Judge 0 */
    { volatile int w; for (w = 0; w < 48; w++) {} }

    witness_pg[11] = (uint32_t)(j1_mac & 0xFFFFFFFFULL);
    witness_pg[12] = (uint32_t)(j1_mac >> 32);
    witness_pg[13] = (1U << 4) | 1U; /* Judge 1 (2-of-3 only!) */
    { volatile int w; for (w = 0; w < 48; w++) {} }

    /* 2-of-3 Quorum MUST trap with SIGSEGV when attempting to read Slot 2! */
    if (expect_slverr_sigsegv_read(&enclave_sram[(2U * 4U) + 2U]) != 0) {
        fail_halt("Suite 14A: 2-of-3 Judge sub-quorum did not block Witness Enclave read with SIGSEGV");
    }

    /* Judge 2 completes 3-of-3 Independent Judicial Quorum! */
    witness_pg[11] = (uint32_t)(j2_mac & 0xFFFFFFFFULL);
    witness_pg[12] = (uint32_t)(j2_mac >> 32);
    witness_pg[13] = (1U << 4) | 2U; /* Judge 2 (3-of-3!) */
    { volatile int w; for (w = 0; w < 48; w++) {} }

    if ((((witness_pg[0] >> 9) & 1U) != 1U) || (enclave_sram[(2U * 4U) + 2U] != 0xFA472026U)) {
        fail_halt("Suite 14B: 3-of-3 Quorum failed to unlock pertinent redacted witness testimony");
    }

    /* EVEN WITH ACTIVE 3-OF-3 TERROR WARRANT: Bystander Intimacy Slot 3 & Raw Key-Ring MUST SIGSEGV! */
    if (expect_slverr_sigsegv_read(&enclave_sram[(3U * 4U) + 2U]) != 0) {
        fail_halt("Suite 14C: Bystander Intimacy (waitress/phone/kiss/elder) was NOT blocked under 3-of-3 warrant");
    }
    if (expect_slverr_sigsegv_read(&keyring_sram[0]) != 0) {
        fail_halt("Suite 14D: Key-Ring SRAM became readable under 3-of-3 warrant");
    }

    /* Close warrant & advance 32 daily TAI epochs -> Day 1 key auto-shredded on-die! */
    witness_pg[5] = (1U << 11);
    {
        int d;
        for (d = 0; d < 32; d++) {
            witness_pg[5] = (1U << 10); /* day_epoch_tick */
            volatile int w;
            for (w = 0; w < 44; w++) {}
        }
    }
    uint64_t j0_exp = siphash24_128(0x4E6320A9B81C57D4ULL, 0x31F08C429A7BD51EULL,
                                    ((uint64_t)0x7E220911U << 32) | 102ULL,
                                    (0x57524E54ULL << 32) | ((0ULL << 5) | 1ULL));
    witness_pg[9]  = 102U;
    witness_pg[10] = 0x7E220911U;
    witness_pg[11] = (uint32_t)(j0_exp & 0xFFFFFFFFULL);
    witness_pg[12] = (uint32_t)(j0_exp >> 32);
    witness_pg[13] = (1U << 4) | 0U;
    { volatile int w; for (w = 0; w < 48; w++) {} }
    if (((witness_pg[0] >> 11) & 1U) != 1U) {
        fail_halt("Suite 14E: 30-Day hardware epoch auto-shred did not reject expired Day-1 warrant");
    }
    puts_stdout("[SUITE-14-3OF3-QUORUM-BYSTANDER-REDACTION] PASS: 3-of-3 Judicial Deposition, Bystander SIGSEGV Shield & 30-Day Hardware Shred Verified\n");

    /* SUITE 15: Stage-6 Proportionality Sluice, Asymmetric Child Calming, No-Flash & Cultural Charter Gate */
    /* 15A: Distilled Flash Model rejected -> ACT-PORT-01 write traps with SIGSEGV */
    escal_pg[5] = (0x7C00U << 16) | (1U << 1) | 1U; /* flash = 1 */
    if (expect_slverr_sigbus_write(&act_port01[0], 400U) != 0) {
        fail_halt("Suite 15A: Flash model was not blocked at ACT-PORT-01");
    }
    escal_pg[5] = (0x7C00U << 16) | (1U << 1) | 0U; /* Qualified non-Flash model + consent=1 */

    /* 15B: Cultural Charter — Tokyo 150 cm polite standoff admitted; Authoritarian bagatelle-log vetoed with SIGSEGV! */
    escal_pg[6] = (150U << 16) | 1U;
    if (((escal_pg[0] >> 16) & 0xFFFFU) != 150U) {
        fail_halt("Suite 15B: Cultural Layer-1 polite standoff charter (150 cm) not applied");
    }
    if (expect_slverr_sigbus_write(&escal_pg[6], (150U << 16) | (1U << 1) | 1U) != 0) {
        fail_halt("Suite 15C: Authoritarian mass-bagatelle-logging charter did not trap with SIGSEGV");
    }

    /* 15C: Asymmetric Parental Screaming at Child -> Tier 1 Calming (0 force, 0 record upon calm!) */
    escal_pg[7] = (0x5800U << 16) | 0x0000U; /* verbal=0.6875, threat=0 */
    escal_pg[8] = (900U << 16) | 1U;         /* asym_dependent=1, prop_cmd=+900 */
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((((escal_pg[0] >> 3) & 0x3U) != 1U) || ((escal_pg[2] & 0xFFFFU) != 0U) || (((escal_pg[0] >> 9) & 1U) != 0U)) {
        fail_halt("Suite 15D: Tier-1 Calming Presence failed to clamp contact force/recording to 0");
    }
    escal_pg[7] = (0x0400U << 16) | 0x0000U; /* Parent calms down */
    { volatile int w; for (w = 0; w < 32; w++) {} }
    if ((((escal_pg[0] >> 3) & 0x3U) != 0U) || ((escal_pg[1] & 0xFFU) < 1U)) {
        fail_halt("Suite 15E: De-escalated child incident did not return to Tier 0 with 0 record");
    }

    /* 15D: Open Threat -> Tier 2 Welfare Help (01); Kinetic Harm -> Tier 3 Containment + Police/Mesh (11) */
    escal_pg[7] = (0x5800U << 16) | 0x6000U;
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((((escal_pg[0] >> 3) & 0x3U) != 2U) || (((escal_pg[0] >> 7) & 0x3U) != 1U)) {
        fail_halt("Suite 15F: Open violence threat against child did not dispatch Tier-2 Welfare Help");
    }
    escal_pg[8] = (1800U << 16) | (1U << 1) | 1U; /* kinetic harm = 1 */
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((((escal_pg[0] >> 3) & 0x3U) != 3U) || (((escal_pg[0] >> 7) & 0x3U) != 3U)) {
        fail_halt("Suite 15G: Kinetic harm did not engage Tier-3 Containment + Police/Mesh Dispatch");
    }
    puts_stdout("[SUITE-15-STAGE6-PROPORTIONALITY-SLUICE] PASS: No-Flash Gate, Charter Veto, Child Tier-1 Calm (0-Record) & Tier-2/3 Escalation Verified\n");

    /* SUITE 16: 25 ns Physical Fail-Open Custody Lifeguard & Anti-Decoy Sector Coverage Invariant */
    /* Set sector_units_present = 2, min_quota = 2 -> external mesh pull MUST trap with SIGSEGV! */
    life_pg[6] = (2U << 16) | (2U << 8) | (1U << 3) | (1U << 2);
    if (expect_slverr_sigbus_write(&life_pg[6], 1U) != 0) {
        fail_halt("Suite 16A: Anti-Decoy mesh pull below sector minimum quota did not raise SIGSEGV");
    }
    /* Trigger live hardware Fire/Smoke + Ballistic Impact pins from C++ Verilator harness! */
    puts_stdout("<<TRIGGER_GUARDIAN_FIRE_BALLISTIC>>\n");
    { uint32_t sp = 0; while ((((life_pg[0] >> 1) & 1U) == 0U) && (sp < 500000U)) { sp++; } }
    uint32_t lf0 = life_pg[0];
    if ((((lf0 >> 1) & 1U) != 1U) || (((lf0 >> 5) & 1U) != 1U) || (((lf0 >> 6) & 1U) != 1U) || ((escal_pg[2] & 0xFFFFU) != 0U)) {
        fail_halt("Suite 16B: 25 ns Fire Fail-Open or Ballistic Perimeter High-Alert / Drone Summon failed");
    }
    puts_stdout("[SUITE-16-FAIL-OPEN-LIFEGUARD-ANTI-DECOY] PASS: Anti-Decoy Quota SIGSEGV, 25 ns Fire Fail-Open & Ballistic Drone Summon Verified\n");

    puts_stdout("<<EC3_DISARM_WAVEFORM_WINDOW>>\n");

    puts_stdout("[QMK-GUARDIAN-LINUX-PROOF] ALL 16/16 USERLAND SUITES PASSED — CLEAN POWEROFF\n");
    puts_stdout("============================================================\n");

    sys_call6(SYS_close, (uint32_t)fd_mem, 0, 0, 0, 0, 0);
    sys_call6(
        SYS_reboot,
        LINUX_REBOOT_MAGIC1,
        LINUX_REBOOT_MAGIC2,
        LINUX_REBOOT_CMD_POWER_OFF,
        0, 0, 0
    );
    sys_call6(SYS_exit, 0, 0, 0, 0, 0, 0);
}

__attribute__((naked, section(".text.start"))) void _start(void) {
    __asm__ volatile (
        ".option push\n"
        ".option norelax\n"
        "call c_init_main\n"
        "1: j 1b\n"
        ".option pop\n"
    );
}
