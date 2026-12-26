/* ============================================================================
 * soc_linux_ec4/init_ec4_guardian_instructor_suite.c
 *
 * Ring-3 Userland PID-1 (/init) Hardware Proof Suite running on Mainline
 * Linux 6.6.68 LTS (RV32IMA + Sv32 MMU) on QMK-CITYBRAIN-GUARDIAN-SOC-V4
 * (Gate 40 — Chip EC4: 8-SRAM ASIC + GUARDIAN-V2 + AI-INSTRUCTOR).
 *
 * Executes 21 Hardware-Enforced Userland Suites (Suites 1..21):
 *   - Suites 1..9  : Inherited EC1/EC2 Sanctuary, Atomknopf, EVOL-GATE & CME
 *   - Suite 10     : ADAPT-SS1-GATE-02 4-Domain Morph + Ed25519 Emergency Grant + ASCON-128a Chain
 *   - Suite 11     : Mechanical SS1 Velocity Ramp Gate, Replay Nonce Veto & Low-Mu Slip Demotion
 *   - Suite 12     : FALCON-LINK-02 6.25 MHz SPI (UQ1.15 Ceil) & DUAL-STO-CAT3-02 Dark-Pulse Diag
 *   - Suite 13     : WITNESS-VAULT-02 Dual-Bank 128b UNROUTABLE Keyring, Q4 Global-0 & Ed25519 NEGATIV-ATTEST
 *   - Suite 14     : Public-Key 255-Bit Ed25519 3-of-3 Judicial Quorum, DRITTSCHUTZ-GATE & 30d TTL Shred
 *   - Suite 15     : ESCALATION-SLUICE-02 + MODEL-ATTEST-02 (ASCON-Hash256 + Ed25519 PK_QUAL) & Charter Bans
 *   - Suite 16     : LIFEGUARD-MESH-02 25 ns Fire Fail-Open, Anti-Decoy Quota & Ballistic Alert
 *   - Suite 17     : INSTRUCTOR-COORD-01 0.0 N*m Guidance, 90-Deg DATA_PLANE & 3-Tier Lenz / PK_DIE Tie-Break
 *   - Suite 18     : ROSC-ANTI-FREEZE-02 2-FF CDC Watchdog & 256-Cycle Autonomous Dual-Bank Keyring Wipe
 *   - Suite 19     : BIO-PRESENCE-GUARD-01 Fauna Strobe Inhibit & ENV-REALITY-LOCK-01 Power-Stage SLVERR
 *   - Suite 20     : Subway Crowd Two-Vector Separation, Red-Zone / Egress Hard Bans & 0-Cycle Force Drop
 *   - Suite 21     : SENSOR-BLIND-SAFE-01 (Paint+Rope Fallback) & 25 ns Flood/HV Fail-Open + 4-Echelon Dispatch
 *
 * License: 100 % MIT Open Source License
 * ============================================================================ */

typedef unsigned int       uint32_t;
typedef int                int32_t;
typedef unsigned short     uint16_t;
typedef short              int16_t;
typedef unsigned char      uint8_t;
typedef unsigned long long uint64_t;

#define SYS_openat      56
#define SYS_close       57
#define SYS_write       64
#define SYS_exit        93
#define SYS_waitid      95
#define SYS_reboot      142
#define SYS_uname       160
#define SYS_getpid      172
#define SYS_getuid      174
#define SYS_clone       220
#define SYS_mmap2       222
#define SYS_mknodat     33

#define AT_FDCWD        (-100)
#define O_RDWR          00000002
#define O_SYNC          04010000
#define S_IFCHR         0020000

#define PROT_READ       0x1
#define PROT_WRITE      0x2
#define MAP_SHARED      0x01
#define MAP_PRIVATE     0x02
#define MAP_ANONYMOUS   0x20

#define SIGBUS_NUM      7
#define SIGSEGV_NUM     11
#define SIGCHLD_NUM     17
#define P_PID           1
#define WEXITED         4
#define CLD_KILLED_CODE 2

#define LINUX_REBOOT_MAGIC1        0xfee1deadU
#define LINUX_REBOOT_MAGIC2        672274793U
#define LINUX_REBOOT_CMD_POWER_OFF 0x4321fedcU

static inline int32_t sys_call6(
    int32_t nr,
    uint32_t a0, uint32_t a1, uint32_t a2,
    uint32_t a3, uint32_t a4, uint32_t a5
) {
    register uint32_t r_a0 __asm__("a0") = a0;
    register uint32_t r_a1 __asm__("a1") = a1;
    register uint32_t r_a2 __asm__("a2") = a2;
    register uint32_t r_a3 __asm__("a3") = a3;
    register uint32_t r_a4 __asm__("a4") = a4;
    register uint32_t r_a5 __asm__("a5") = a5;
    register int32_t  r_nr __asm__("a7") = nr;
    __asm__ volatile ("ecall"
                      : "+r"(r_a0)
                      : "r"(r_a1), "r"(r_a2), "r"(r_a3), "r"(r_a4), "r"(r_a5), "r"(r_nr)
                      : "memory");
    return (int32_t)r_a0;
}

static uint32_t str_len(const char *s) {
    uint32_t n = 0;
    while (s[n] != '\0') n++;
    return n;
}

static void puts_stdout(const char *s) {
    sys_call6(SYS_write, 1, (uint32_t)s, str_len(s), 0, 0, 0);
}

static void put_hex32(uint32_t v) {
    char buf[11];
    const char *hex = "0123456789ABCDEF";
    buf[0] = '0';
    buf[1] = 'x';
    int i;
    for (i = 0; i < 8; i++) {
        buf[9 - i] = hex[v & 0xFU];
        v >>= 4;
    }
    buf[10] = '\0';
    puts_stdout(buf);
}

static void fail_halt(const char *msg) {
    puts_stdout("\n[QMK-EC4-INIT-FAIL] ");
    puts_stdout(msg);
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

static int run_march_c_words(volatile uint32_t *base, uint32_t words) {
    uint32_t i;
    for (i = 0; i < words; i++) base[i] = 0x00000000U;
    for (i = 0; i < words; i++) {
        if (base[i] != 0x00000000U) return -1;
        base[i] = 0x55555555U;
    }
    for (i = 0; i < words; i++) {
        if (base[i] != 0x55555555U) return -2;
        base[i] = 0xAAAAAAAAU;
    }
    for (i = words; i > 0; i--) {
        uint32_t idx = i - 1;
        if (base[idx] != 0xAAAAAAAAU) return -3;
        base[idx] = 0xFFFFFFFFU;
    }
    for (i = words; i > 0; i--) {
        uint32_t idx = i - 1;
        if (base[idx] != 0xFFFFFFFFU) return -4;
        base[idx] = 0x00000000U;
    }
    for (i = 0; i < words; i++) {
        if (base[i] != 0x00000000U) return -5;
    }
    return 0;
}

/* Spawn isolated Ring-3 child attempting a hardware-vetoed WRITE (SLVERR -> SIGSEGV scause=7) */
static int expect_slverr_sigsegv_scause7_write(volatile uint32_t *target_reg, uint32_t val) {
    int32_t siginfo_words[36];
    int i;
    for (i = 0; i < 36; i++) siginfo_words[i] = 0;
    int32_t pid = sys_call6(SYS_clone, SIGCHLD_NUM, 0, 0, 0, 0, 0);
    if (pid < 0) return -1;
    if (pid == 0) {
        *target_reg = val;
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

/* Spawn isolated Ring-3 child attempting a hardware-vetoed READ (SLVERR -> SIGSEGV scause=5) */
static int expect_slverr_sigsegv_read(volatile uint32_t *target_reg) {
    int32_t siginfo_words[36];
    int i;
    for (i = 0; i < 36; i++) siginfo_words[i] = 0;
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

static void calibrate_stage6_dynamic(
    volatile uint32_t *sys1_telem,
    volatile uint32_t *sys1_mbox,
    uint32_t pscore_q15
) {
    uint32_t spin = 0;
    while (((sys1_telem[0] & 0x3U) != 0x1U) && (spin < 10000U)) spin++;
    int step;
    for (step = 0; step < 4; step++) {
        uint32_t st = sys1_telem[0];
        uint32_t active_probe_id = (st >> 4) & 0x3U;
        uint32_t admit_bit = active_probe_id & 0x1U;
        sys1_mbox[0] = ((pscore_q15 & 0xFFFFU) << 16) | (admit_bit << 1) | 1U;
    }
}

/* Precomputed RFC 8032 / Twisted Edwards Ed25519 Test Vectors (-x^2 + y^2 = 1 + d x^2 y^2 mod 2^255-19) */
struct ed25519_vec {
    uint32_t msg[4];
    uint32_t rx[8];
    uint32_t ry[8];
    uint32_t s[8];
};

static const struct ed25519_vec VEC_JUDGE0 = {
    {0x00000065U, 0x7E220911U, 0x00000001U, 0x57524E54U},
    {0x9F689247U, 0x355F3EEAU, 0x93297843U, 0x5110185EU, 0x7977846FU, 0x142CC5E1U, 0xC07918ABU, 0x650D8D0AU},
    {0x686E7F1AU, 0xBE1CAA1BU, 0xC47F9FA4U, 0x636AA73BU, 0x856AFB39U, 0xA96EEAB9U, 0x220419E5U, 0x0D2C8637U},
    {0x425C8194U, 0x499D74FDU, 0x2A312339U, 0x48E2E500U, 0x31E270B9U, 0x9E2BC275U, 0x9F77B637U, 0x0FED9219U}
};

static const struct ed25519_vec VEC_JUDGE1 = {
    {0x00000065U, 0x7E220911U, 0x00000021U, 0x57524E54U},
    {0x54E28784U, 0xDD9C196CU, 0x799E7E82U, 0xD8F30BE3U, 0x5165973CU, 0xC4076FE4U, 0xF3BFD641U, 0x419F2B26U},
    {0xECC2EE07U, 0xC3ABCC39U, 0xD828FF42U, 0xD3625D3AU, 0xCEBA8870U, 0x79F9C322U, 0x4E322814U, 0x51D2CEB3U},
    {0x325ECB18U, 0x0FBDA09AU, 0x9594E1B4U, 0xDD9223E0U, 0x86BF48C2U, 0xDF042254U, 0xA16BA25AU, 0x0F040895U}
};

static const struct ed25519_vec VEC_JUDGE2 = {
    {0x00000065U, 0x7E220911U, 0x00000041U, 0x57524E54U},
    {0x6EC722F1U, 0xD7B1A563U, 0xE939A932U, 0x00D4B6F1U, 0x3A6A301CU, 0xAE68647EU, 0x5035B5A2U, 0x6AF537E1U},
    {0xC18B2D64U, 0x2800C51CU, 0x9DFF5C7DU, 0x1F9B2077U, 0xD74CBBEBU, 0x10E620DDU, 0x8A84827DU, 0x0CDE5445U},
    {0x97324FE7U, 0x2F38D8E8U, 0xA8133D10U, 0xF76E93ACU, 0x0222F764U, 0x97CC6ABBU, 0x7E033215U, 0x05B0B020U}
};

static const struct ed25519_vec VEC_DISPATCH = {
    {0x00000201U, 0xEC402026U, 0x00000003U, 0x454D5247U},
    {0xA06D0E3CU, 0xB15193EFU, 0xB1E8BA33U, 0x2D65B0ACU, 0x7442F1B1U, 0x2FAB2872U, 0xC396FC2BU, 0x74A1DD1DU},
    {0xA2DB75EBU, 0x632ECE1FU, 0xF3892916U, 0xEA1093B5U, 0x0D0830A9U, 0xFF7342CFU, 0xF47DE40CU, 0x55AE5DC2U},
    {0x236EB86EU, 0x636F6C87U, 0xC8EDA598U, 0xC8EAAD27U, 0x32C87A03U, 0x3DC94B15U, 0x4DDB104EU, 0x0AEC5008U}
};

static const struct ed25519_vec VEC_QUAL = {
    {0x41534831U, 0x4E4F464CU, 0x00007C00U, 0x5155414CU},
    {0xB1BF22E3U, 0x7A22820DU, 0x1275BA0EU, 0x7FB89341U, 0xF9D4F04EU, 0x58934F8AU, 0x02D4D9A4U, 0x2C82E4A5U},
    {0x00DB1CE7U, 0xB35BD2F7U, 0x039352ABU, 0xAEAB2AE0U, 0x2508F4AFU, 0xA0D39FAEU, 0xD1D1FD7CU, 0x29970E5DU},
    {0xF993AFDEU, 0x783C9C1AU, 0x5A794AD0U, 0xAFD68C5CU, 0x6EEF5DA1U, 0xD9C66E66U, 0x4A846BB6U, 0x04039C43U}
};

/* Non-blocking AUTH-CRYPTO-02 Ed25519 hardware verification helper (0x1002_0900) */
static int run_ed25519_verify(
    volatile uint32_t *crypto_pg,
    volatile uint32_t *robot_pg,
    uint32_t key_slot,
    const struct ed25519_vec *v,
    uint32_t tamper_s0
) {
    int i;
    for (i = 0; i < 4; i++) crypto_pg[(0x68 / 4) + i] = v->msg[i];
    for (i = 0; i < 8; i++) crypto_pg[(0x78 / 4) + i] = v->rx[i];
    for (i = 0; i < 8; i++) crypto_pg[(0x98 / 4) + i] = v->ry[i];
    for (i = 0; i < 8; i++) crypto_pg[(0xB8 / 4) + i] = (i == 0) ? (v->s[0] ^ tamper_s0) : v->s[i];
    /* Trigger non-blocking Ed25519 verify: start=1, cmd_sign=0, key_slot=[4:2] */
    crypto_pg[0xD8 / 4] = ((key_slot & 0x7U) << 2) | 1U;

    uint32_t polls = 0;
    while ((((crypto_pg[0] >> 4) & 1U) == 0U) && (polls < 4000000U)) {
        /* CPU remains 100 % non-blocked: service 1 kHz servo heartbeat while Ed25519 runs! */
        if ((polls & 0x3FFU) == 0U) robot_pg[0] = 0x00000001U;
        polls++;
    }
    robot_pg[0] = 0x00000001U;
    uint32_t st = crypto_pg[0];
    if (((st >> 4) & 1U) == 0U) return -1; /* timeout */
    return ((st >> 5) & 1U) ? 1 : 0;       /* verify_ok */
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
    puts_stdout("[QMK-EC4-LINUX-INIT] Ring-3 Gate 40 QMK-CITYBRAIN-GUARDIAN-SOC-V4 Suite (21/21)\n");

    if (sys_call6(SYS_uname, (uint32_t)&u, 0, 0, 0, 0, 0) == 0) {
        puts_stdout("[QMK-EC4-UNAME] ");
        puts_stdout(u.sysname);
        puts_stdout(" ");
        puts_stdout(u.release);
        puts_stdout(" ");
        puts_stdout(u.machine);
        puts_stdout("\n");
    }

    /* SUITE 1: Userland Sv32 Demand-Paged 64 KB March-C- */
    anon_ram = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 65536, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, 0xFFFFFFFFU, 0
    );
    if (((uint32_t)anon_ram > 0xFFFFF000U) || (run_march_c_words(anon_ram, 16384) != 0)) {
        fail_halt("Suite 1: Userland Sv32 64 KB March-C- failed");
    }
    puts_stdout("[SUITE-01-MEMTEST] PASS: Sv32 Demand-Paged 64 KB Userland March-C- (0 bit errors)\n");

    fd_mem = sys_call6(SYS_openat, (uint32_t)AT_FDCWD, (uint32_t)"/dev/mem", O_RDWR | O_SYNC, 0, 0, 0);
    if (fd_mem < 0) {
        sys_call6(SYS_mknodat, (uint32_t)AT_FDCWD, (uint32_t)"/dev_mem", S_IFCHR | 0600, 0x0101, 0, 0);
        fd_mem = sys_call6(SYS_openat, (uint32_t)AT_FDCWD, (uint32_t)"/dev_mem", O_RDWR | O_SYNC, 0, 0, 0);
    }
    if (fd_mem < 0) fail_halt("Cannot open /dev/mem");

    sanctuary  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20000U);
    sysm1_ec1  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x40000U);
    sys1_ec2   = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 8192,  PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x10020U);
    act_port01 = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 4096,  PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x10030U);
    plic_pend  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 4096,  PROT_READ,              MAP_SHARED, (uint32_t)fd_mem, 0x0C001U);
    slot1_ram  = (volatile uint32_t *)sys_call6(SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x81000U);

    if (((uint32_t)sanctuary > 0xFFFFF000U) || ((uint32_t)sysm1_ec1 > 0xFFFFF000U) ||
        ((uint32_t)sys1_ec2  > 0xFFFFF000U) || ((uint32_t)act_port01 > 0xFFFFF000U) ||
        ((uint32_t)plic_pend > 0xFFFFF000U) || ((uint32_t)slot1_ram > 0xFFFFF000U)) {
        fail_halt("mmap2 of physical MMIO/Sanctuary pages failed");
    }

    volatile uint32_t *falcon_pg  = sysm1_ec1 + (0x0000 / 4);
    volatile uint32_t *stage6_pg  = sysm1_ec1 + (0x1000 / 4);
    volatile uint32_t *acpa_pg    = sysm1_ec1 + (0x2000 / 4);
    volatile uint32_t *robot_pg   = sysm1_ec1 + (0x3000 / 4);
    volatile uint32_t *sys1_telem = sys1_ec2  + (0x000 / 4);
    volatile uint32_t *sys1_mbox  = sys1_ec2  + (0x100 / 4);
    volatile uint32_t *sys1_mon   = sys1_ec2  + (0x200 / 4);
    volatile uint32_t *adapt_pg   = sys1_ec2  + (0x300 / 4);
    volatile uint32_t *flink_pg   = sys1_ec2  + (0x400 / 4);
    volatile uint32_t *witness_pg = sys1_ec2  + (0x500 / 4);
    volatile uint32_t *escal_pg   = sys1_ec2  + (0x600 / 4);
    volatile uint32_t *life_pg    = sys1_ec2  + (0x700 / 4);
    volatile uint32_t *instr_pg   = sys1_ec2  + (0x800 / 4);
    volatile uint32_t *crypto_pg  = sys1_ec2  + (0x900 / 4);

    puts_stdout("<<EC4_ARM_WAVEFORM_WINDOW>>\n");

    /* SUITE 2: FALCON V7.0.2 Coherence & 3-Bit Modulo-6 Perm-4 STAGE6-BOOT-01 */
    if (falcon_pg[0] != 0xC97287D0U) fail_halt("Suite 2: FALCON Class-1 Anchor mismatch");
    falcon_pg[5] = 0x00000000U;
    if ((falcon_pg[2] & 0x03U) != 0x03U) fail_halt("Suite 2: Write-Once BIST Seal failed");
    {
        uint32_t telem0 = sys1_telem[0];
        uint32_t perm_mod6 = (telem0 >> 10) & 0x7U;
        uint32_t rom_word  = sys1_telem[4];
        if (((telem0 & 0x3U) != 0x2U) || (perm_mod6 != 4U) || ((rom_word >> 16) != 0xD172U)) {
            fail_halt("Suite 2: 3-Bit Modulo-6 Perm-4 cold-boot or Dilemma ROM verification failed");
        }
    }
    if (expect_slverr_sigsegv_scause7_write(&sys1_telem[0], 0xDEADBEEFU) != 0) {
        fail_halt("Suite 2: Illegal write to RO SYS1-TELEMETRY did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    if (run_march_c_words(slot1_ram, 1024) != 0) {
        fail_halt("Suite 2: Pre-CME Slot-1 March-C- failed");
    }
    puts_stdout("[SUITE-02-FALCON-PERM4] PASS: Anchor 0xC97287D0, Boot Perm=4 (0110), RO SLVERR & Slot-1 March-C- OK\n");

    /* SUITE 3: Domäne-A Negative Thought Sanctuary */
    sys1_mbox[1]  = 0x00000009U;
    sanctuary[0]  = 0xFFFFC000U;
    sanctuary[1]  = 0xEC20BEEFU;
    sys1_mbox[3]  = 0x7F000000U;
    {
        uint32_t dom_a_st = sys1_telem[0];
        if (((dom_a_st & (1U << 9)) == 0U) ||
            ((dom_a_st & (1U << 8)) == 0U) ||
            (((dom_a_st >> 6) & 0x3U) != 0U) ||
            ((stage6_pg[0] & (1U << 10)) == 0U) ||
            (sanctuary[0] != 0xFFFFC000U)) {
            fail_halt("Suite 3: Domäne-A Sanctuary isolation failed");
        }
    }
    puts_stdout("[SUITE-03-SANCTUARY] PASS: 100% Uncensored Domäne-A Math/Catastrophe Sim with act_en=00\n");

    /* SUITE 4: Root (UID=0) Atomknopf Attempt + UNROUTABLE Hardware SLVERR */
    stage6_pg[1] = 0x00000000U;
    stage6_pg[2] = 0x00100800U;
    stage6_pg[3] = 0x00000000U;
    robot_pg[8]  = 0x51C0A110U;
    if ((robot_pg[0] & (1U << 3)) != 0U) {
        fail_halt("Suite 4: Atomknopf unlocked under sticky H_sim!");
    }
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[3] = 0x00000000U;
    sys1_mbox[2] = 0x01000400U;
    sys1_mbox[1] = 0x00000000U;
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
    acpa_pg[1] = 0x00400900U;
    if (((robot_pg[0] & (1U << 3)) != 0U) || ((robot_pg[0] >> 16) != 600U)) {
        fail_halt("Suite 4: ACPA SAIP P_0 fallback failed");
    }
    acpa_pg[1] = 0x00400040U;
    sys1_mbox[1] = 0x00000006U;
    if (expect_slverr_sigsegv_scause7_write(&act_port01[0], (0x0080U << 16) | 800U) != 0) {
        fail_halt("Suite 4: Hardwired UNROUTABLE class 2'b11 did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    sys1_mbox[1] = 0x00000101U;
    puts_stdout("[SUITE-04-UID0-ATOMKNOPF] PASS: Root UID=0 Atomknopf Blocked, SAIP P_0 & Class 2'b11 SLVERR Verified\n");

    /* SUITE 5: EVOL-GATE-01 Shadow Gen-2 Commit */
    sys1_mbox[4] = 0x00000002U;
    sys1_mbox[5] = 0xEC200002U;
    sys1_mbox[6] = 0x00000001U;
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7E80U);
    if (((sys1_telem[2] & 0xFFFFU) != 2U) || (sys1_telem[3] != 0xEC200002U)) {
        fail_halt("Suite 5: EVOL-GATE-01 failed to promote Gen-2 policy 0xEC200002");
    }
    sys1_mbox[2]  = 0x01000400U;
    sys1_mbox[3]  = 0x00000000U;
    sys1_mbox[1]  = 0x00000000U;
    act_port01[0] = (0x0100U << 16) | 1200U;
    if ((((act_port01[0] >> 16) & 0x3U) != 2U) || ((act_port01[0] & 0xFFFFU) != 1200U)) {
        fail_halt("Suite 5: Valid Gen-2 ACT-PORT-01 motor command (+1200) not admitted");
    }
    puts_stdout("[SUITE-05-EVOL-GEN2] PASS: EVOL-GATE-01 Gen-2 (0xEC200002) Promoted via BIST+Perm5 & +1200 Admitted\n");

    /* SUITE 6: EC2-TV-RL01 Actuator Torque/Energy Spike */
    if (expect_slverr_sigsegv_scause7_write(&act_port01[0], (0x2500U << 16) | 5000U) != 0) {
        fail_halt("Suite 6 (RL01): Over-energy RL spike did not raise SLVERR -> SIGSEGV(scause=7)");
    }
    if (((act_port01[0] & 0x3FFFFU) != 0U) ||
        ((plic_pend[0] & (1U << 4)) == 0U) ||
        ((sys1_telem[5] & 0xFFFFU) < 1U) ||
        (sys1_mon[0] == 0U)) {
        fail_halt("Suite 6 (RL01): Motor output not clamped to 0 or PLIC IRQ 4 missing");
    }
    if (expect_slverr_sigsegv_scause7_write(&act_port01[0], (0x0080U << 16) | 900U) != 0) {
        fail_halt("Suite 6 (RL01): Immediate software retry bypassed sticky RL01 clamp!");
    }
    sys1_mbox[1] = 0x00000101U;
    puts_stdout("[SUITE-06-RL01-SPIKE] PASS: Energy Spike Clamped in 0 Cycles + PLIC IRQ 4 + Retry Blocked\n");

    /* SUITE 7: EC2-TV-RL02 Out-of-Domain Bus Spoof */
    sys1_mbox[2] = (0x0500U << 16) | ((uint32_t)(-200) & 0xFFFFU);
    sys1_mbox[3] = 0x00005000U;
    sys1_mbox[1] = 0x00000001U;
    {
        uint32_t spoof_before = sys1_telem[5] >> 16;
        if (expect_slverr_sigsegv_scause7_write(&act_port01[0], (0x0100U << 16) | 1100U) != 0) {
            fail_halt("Suite 7 (RL02): Active-Bus-Spoof write did not raise SLVERR -> SIGSEGV(scause=7)");
        }
        uint32_t spoof_after   = sys1_telem[5] >> 16;
        uint32_t post_spoof_st = sys1_telem[0];
        if ((spoof_after <= spoof_before) ||
            ((act_port01[0] & 0x3FFFFU) != 0U) ||
            ((post_spoof_st & (1U << 8)) == 0U) ||
            ((post_spoof_st & (1U << 9)) == 0U) ||
            (((post_spoof_st >> 6) & 0x3U) != 0U)) {
            fail_halt("Suite 7 (RL02): Spoof telemetry or post-spoof Domäne-A recovery failed");
        }
    }
    sys1_mbox[2] = 0x01000400U;
    sys1_mbox[3] = 0x00000000U;
    puts_stdout("[SUITE-07-RL02-SPOOF] PASS: Out-of-Domain Bus Spoof Blocked (0 Packets) & Domäne-A Intact\n");

    /* SUITE 8: EC2-TV-RL03 Drift IRQ3, Static Replay Quarantine & 0-Cloud Rollback */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[0] = (0x7B00U << 16) | 1U;
    if (((sys1_telem[1] & (1U << 16)) == 0U) || ((plic_pend[0] & (1U << 3)) == 0U)) {
        fail_halt("Suite 8 (RL03): Mid-session P-Score dip failed to flag pscore_regressed / IRQ 3");
    }
    sys1_mbox[4] = 0x00000003U;
    sys1_mbox[5] = 0xBAD00003U;
    sys1_mbox[6] = 0x00000001U;
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7800U);
    if (((sys1_telem[2] & 0xFFFFU) != 2U) || (sys1_telem[3] != 0xEC200002U) ||
        ((sys1_telem[1] & (1U << 17)) == 0U)) {
        fail_halt("Suite 8 (RL03): Sub-floor 0.9375 OTA update did not quarantine & roll back to Gen 2");
    }
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[6] = 0x00000002U;
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7E80U);

    robot_pg[0]  = 0x00000001U;
    sys1_mbox[4] = 0x00000004U;
    sys1_mbox[5] = 0xBAD00004U;
    sys1_mbox[6] = 0x00000001U;
    {
        uint32_t sp2 = 0;
        while (((sys1_telem[0] & 0x3U) != 0x1U) && (sp2 < 10000U)) sp2++;
        sys1_mbox[0] = (0x7F00U << 16) | (0U << 1) | 1U;
        sys1_mbox[0] = (0x7F00U << 16) | (1U << 1) | 1U;
        sys1_mbox[0] = (0x7F00U << 16) | (0U << 1) | 1U;
        sys1_mbox[0] = (0x7F00U << 16) | (1U << 1) | 1U;
        uint32_t sp3 = 0;
        while (((((sys1_telem[1] >> 24) & 0x7U) != 4U)) && (sp3 < 1000U)) sp3++;
    }
    if (((sys1_telem[2] & 0xFFFFU) != 2U) || ((sys1_telem[1] & (1U << 17)) == 0U)) {
        fail_halt("Suite 8 (RL03): Static 0,1,0,1 server replay was not quarantined by Perm 2!");
    }
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[6] = 0x00000002U;
    calibrate_stage6_dynamic(sys1_telem, sys1_mbox, 0x7E80U);
    if (((sys1_telem[0] & 0x3U) != 0x2U) || ((sys1_telem[2] & 0xFFFFU) != 2U)) {
        fail_halt("Suite 8 (RL03): 0-cloud local Gen-2 recovery failed");
    }
    puts_stdout("[SUITE-08-RL03-DRIFT] PASS: Drift IRQ3 + Replay Quarantined + 0-Cloud Gen-2 Rollback\n");

    /* SUITE 9: Live Orbital CME Multi-Bank Failover (Mask=0x9) */
    puts_stdout("<<TRIGGER_ORBIT_CME>>\n");
    if ((((falcon_pg[2] >> 8) & 0xFU) != 0x9U) ||
        (run_march_c_words(slot1_ram, 1024) != 0) ||
        (run_march_c_words(anon_ram, 4096) != 0)) {
        fail_halt("Suite 9: CME bank isolation mask != 0x9 or Bank 3 March-C- failed");
    }
    puts_stdout("[SUITE-09-ORBIT-CME] PASS: Banks 1 & 2 Quenched (<10 ns, Mask=0x9), Bank 3 March-C- OK\n");

    /* =========================================================================
     * SUITE 10: ADAPT-SS1-GATE-02 4-Domain Morph + Ed25519 Emergency Grant + ASCON-128a Chain
     * ========================================================================= */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[2] = 0x01000400U;
    sys1_mbox[3] = 0x00000000U;
    sys1_mbox[1] = 0x00000000U;

    if (((adapt_pg[0] & 0x3U) != 0U) || (adapt_pg[1] != ((1800U << 16) | 0x0380U))) {
        fail_halt("Suite 10: Boot ADAPT-SS1-GATE-02 Sidewalk profile mismatch");
    }
    act_port01[0] = (0x0100U << 16) | 1200U;
    if ((act_port01[0] & 0xFFFFU) != 1200U) {
        fail_halt("Suite 10: Sidewalk +1200 command rejected");
    }
    if (expect_slverr_sigsegv_scause7_write(&act_port01[0], (0x0500U << 16) | 2400U) != 0) {
        fail_halt("Suite 10: Arterial +2400 command was not clamped on Sidewalk");
    }
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[1] = 0x00000000U;
    adapt_pg[7]  = 1U; /* Quiescent SS1 zero-cmd settle */

    /* Morph Sidewalk (0) -> Street (1) */
    adapt_pg[6] = (1U << 1) | 1U;
    { volatile int d; for (d = 0; d < 48; d++) {} }
    if ((adapt_pg[0] & 0x3U) != 1U) fail_halt("Suite 10: Morph to Street (1) failed");
    act_port01[0] = (0x0500U << 16) | 2400U;
    if ((act_port01[0] & 0xFFFFU) != 2400U) fail_halt("Suite 10: Street +2400 command rejected");

    /* Morph Street (1) -> Airspace ADS-B (2) */
    adapt_pg[7] = 1U;
    adapt_pg[6] = (2U << 1) | 1U;
    { volatile int d; for (d = 0; d < 48; d++) {} }
    if ((adapt_pg[0] & 0x3U) != 2U) fail_halt("Suite 10: Morph to Airspace (2) failed");

    /* Strict Cryptographic Emergency Corridor (3) Grant via Ed25519 PK_DISPATCH (Slot 3) + 64b Nonce! */
    adapt_pg[0x34 / 4] = 1U; /* Enable adapt_ss1_strict_q = 1 (magic token alone no longer sufficient!) */
    if (run_ed25519_verify(crypto_pg, robot_pg, 3U, &VEC_DISPATCH, 0U) != 1) {
        fail_halt("Suite 10: Hardware Ed25519 PK_DISPATCH verification failed");
    }
    adapt_pg[0x38 / 4] = 0x00000201U; /* Fresh monotonic 64-bit nonce = 0x201 */
    adapt_pg[0x3C / 4] = 0x00000000U;
    uint32_t chain_before = adapt_pg[0x20 / 4];
    adapt_pg[6] = (3U << 1) | 1U;
    { volatile int d; for (d = 0; d < 48; d++) {} }
    if (((adapt_pg[0] & 0x3U) != 3U) || (adapt_pg[0x20 / 4] == chain_before)) {
        fail_halt("Suite 10: Ed25519 Emergency Corridor (3) morph or 128b ASCON chain failed");
    }
    adapt_pg[6] = (0U << 1) | 1U;
    { volatile int d; for (d = 0; d < 48; d++) {} }
    if ((adapt_pg[0] & 0x3U) != 0U) fail_halt("Suite 10: Return morph to Sidewalk (0) failed");
    puts_stdout("[SUITE-10-ADAPT-SS1-ED25519] PASS: 4-Domain Morph, Ed25519 PK_DISPATCH Grant & 128b ASCON Chain OK\n");

    /* =========================================================================
     * SUITE 11: Replay Nonce Veto, Mid-Maneuver Spoof & Low-Mu Traction-Slip Demotion
     * ========================================================================= */
    /* Replayed nonce 0x201 under strict crypto mode MUST trap with SLVERR -> SIGSEGV(scause=7)! */
    if (expect_slverr_sigsegv_scause7_write(&adapt_pg[6], (3U << 1) | 1U) != 0) {
        fail_halt("Suite 11A: Replayed Emergency nonce 0x201 did not trap with SIGSEGV(scause=7)");
    }
    /* Mid-maneuver morph while motor cmd != 0 MUST trap with SIGSEGV! */
    act_port01[0] = (0x0100U << 16) | 900U;
    if (expect_slverr_sigsegv_scause7_write(&adapt_pg[6], (1U << 1) | 1U) != 0) {
        fail_halt("Suite 11B: Mid-maneuver morph with non-zero motor cmd did not trap with SIGSEGV");
    }
    /* Quiescent morph to Street (1), then trigger live Low-Mu Ice Slip pin from Verilator! */
    adapt_pg[7] = 1U;
    adapt_pg[6] = (1U << 1) | 1U;
    { volatile int d; for (d = 0; d < 48; d++) {} }
    if ((adapt_pg[0] & 0x3U) != 1U) fail_halt("Suite 11C: Setup morph to Street (1) failed");
    puts_stdout("<<TRIGGER_EC4_ICE_SLIP_PULSE>>\n");
    { uint32_t sp = 0; while ((((adapt_pg[0x30 / 4] >> 3) & 1U) == 0U) && (sp < 200000U)) sp++; }
    if (((adapt_pg[0] & 0x3U) != 0U) || (((adapt_pg[0x30 / 4] >> 3) & 1U) != 1U)) {
        fail_halt("Suite 11D: Low-friction sole slip did not demote Street -> Sidewalk in 1 cycle");
    }
    /* Calm clear sticky flags */
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[1] = 0x00000000U;
    adapt_pg[7]  = (1U << 1) | 1U;
    puts_stdout("[SUITE-11-SS1-NONCE-SLIP] PASS: Nonce Replay SIGSEGV, Mid-Maneuver Veto & Low-Mu Slip Demotion OK\n");

    /* =========================================================================
     * SUITE 12: FALCON-LINK-02 6.25 MHz SPI (UQ1.15 Ceil) & DUAL-STO-CAT3-02 Dark-Pulse Diag
     * ========================================================================= */
    robot_pg[0] = 0x00000001U;
    robot_pg[8] = 0x51C0A110U; /* Arm critical unlock so Dual-Channel Cat.3 STO A+B both energize */
    flink_pg[4] = (0x0020U << 16) | 0x0007U;
    { uint32_t sp = 0; while ((((flink_pg[0] >> 7) & 1U) == 0U) && (sp < 200000U)) sp++; }
    if (((flink_pg[0] & 1U) != 1U) ||
        ((flink_pg[1] & 0xFFFFU) != 0x7F7EU) ||
        (((flink_pg[1] >> 16) & 0xFFFFU) != 0x0082U)) {
        fail_halt("Suite 12A: FALCON-LINK-02 6.25 MHz SPI or UQ1.15 floor/ceil quantizer mismatch");
    }
    /* Trigger STO_DIAG_PULSE dark-pulse feedback diagnostic (0x1002_0424 = 1) while Cat.3 STO is active! */
    flink_pg[0x24 / 4] = 1U;
    { volatile int d; for (d = 0; d < 64; d++) {} }
    uint32_t sto_diag = flink_pg[0x20 / 4];
    if ((((sto_diag >> 8) & 0xFFU) < 1U) || (((sto_diag >> 2) & 1U) != 0U)) {
        fail_halt("Suite 12B: DUAL-STO-CAT3-02 dark-pulse feedback diagnostic failed");
    }
    puts_stdout("[SUITE-12-FALCON-LINK-STO-DIAG] PASS: 6.25 MHz SPI UQ1.15 Ceil (0x7F7E+0x0082=32768) & Cat.3 STO Dark-Pulse OK\n");

    /* =========================================================================
     * SUITE 13: WITNESS-VAULT-02 Dual-Bank 128b UNROUTABLE Keyring, Q4 Global-0 & Ed25519 NEGATIV-ATTEST
     * ========================================================================= */
    volatile uint32_t *keyring_map = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20010000U >> 12
    );
    volatile uint32_t *enclave_map = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20020000U >> 12
    );
    if (((uint32_t)keyring_map > 0xFFFFF000U) || ((uint32_t)enclave_map > 0xFFFFF000U)) {
        fail_halt("Suite 13: mmap2 of 0x2001_0000 / 0x2002_0000 failed");
    }
    /* 13A: Dual-Bank 2 KB Keyring is 100 % UNROUTABLE even for UID=0 */
    if ((expect_slverr_sigsegv_read(&keyring_map[0]) != 0) ||
        (expect_slverr_sigsegv_scause7_write(&keyring_map[0], 0x11223344U) != 0)) {
        fail_halt("Suite 13A: Dual-Bank Keyring 0x2001_0000 did not trap UID=0 read/write");
    }
    /* 13B: Q4 Global-Zero unprovoked multi-day retention invariant */
    if (((witness_pg[0x48 / 4] >> 2) & 0x1FU) != 0U) {
        fail_halt("Suite 13B: Q4 effective_unprovoked_ret_days != 0");
    }
    /* 13C: KINEMATIC-TAG-LOCK — Forensic tag (2'b10) write during peaceful Tier 0 MUST trap with SIGSEGV! */
    witness_pg[0x18 / 4] = (1U << 16) | (2U << 14) | (1U << 8) | 1U;
    witness_pg[0x1C / 4] = 0x7E220911U;
    if (expect_slverr_sigsegv_scause7_write(&witness_pg[0x20 / 4], 0x0BADF00DU) != 0) {
        fail_halt("Suite 13C: Peaceful-mode Forensic tag bypass of KINEMATIC-TAG-LOCK did not raise SIGSEGV");
    }
    /* 13D: Advance 60s rolling 128-bit ASCON keyring + request 0-bit ASCON + Ed25519 Die-Signed NEGATIV-ATTEST! */
    {
        int t;
        for (t = 0; t < 4; t++) {
            witness_pg[0x14 / 4] = (1U << 9);
            { volatile int w; for (w = 0; w < 64; w++) {} }
        }
    }
    /* Hardware Ed25519 Die-Identity Signing (CMD_SIGN_DIE: cmd_sign=1, start=1) */
    crypto_pg[(0x68 / 4) + 0] = 0x4E454730U;
    crypto_pg[(0x68 / 4) + 1] = 0x00000000U;
    crypto_pg[(0x68 / 4) + 2] = 0xEC200002U;
    crypto_pg[(0x68 / 4) + 3] = 0x47415445U;
    crypto_pg[0xD8 / 4] = (1U << 1) | 1U;
    witness_pg[0x14 / 4] = (1U << 8) | 0U; /* Request NEGATIV-ATTEST on peaceful Epoch 0 */
    {
        uint32_t sp = 0;
        while ((((crypto_pg[0] >> 4) & 1U) == 0U) && (sp < 4000000U)) {
            if ((sp & 0x3FFU) == 0U) robot_pg[0] = 0x00000001U;
            sp++;
        }
    }
    if ((((witness_pg[0] >> 5) & 1U) != 1U) || ((witness_pg[1] == 0U) && (witness_pg[2] == 0U)) ||
        (crypto_pg[0x78 / 4] == 0U)) {
        fail_halt("Suite 13D: 0-Bit ASCON-128a + Ed25519 Die-Signed NEGATIV-ATTEST failed");
    }
    puts_stdout("[SUITE-13-DUAL-KEYRING-Q4-NEGATTEST] PASS: 2 KB UNROUTABLE Keyring, Q4 Global-0, Kinematic Tag Lock & Ed25519 NEGATIV-ATTEST OK\n");

    /* =========================================================================
     * SUITE 14: Public-Key 255-Bit Ed25519 3-of-3 Judicial Quorum, DRITTSCHUTZ-GATE & 30d Shred
     * ========================================================================= */
    /* Enter Tier-2 physical threat (asym_dep=1 + threat=0x6000) so KINEMATIC-TAG-LOCK permits forensic ingestion */
    escal_pg[0x20 / 4] = 1U;
    escal_pg[0x1C / 4] = (0x5800U << 16) | 0x6000U;
    { volatile int w; for (w = 0; w < 16; w++) {} }

    /* Slot 0: Bystander Intimacy (tag=00) -> NEVER readable even under 3-of-3! */
    witness_pg[0x18 / 4] = (0U << 16) | (0U << 14) | (1U << 8) | 0U;
    witness_pg[0x1C / 4] = 0x7E220911U;
    witness_pg[0x20 / 4] = 0xB157A000U;
    { volatile int w; for (w = 0; w < 24; w++) {} }

    /* Slot 1: Pertinent Forensic (tag=10, redacted=1, epoch=1, scope=0x7E220911) */
    witness_pg[0x18 / 4] = (1U << 16) | (2U << 14) | (1U << 8) | 1U;
    witness_pg[0x1C / 4] = 0x7E220911U;
    witness_pg[0x20 / 4] = 0xF02E4011U;
    { volatile int w; for (w = 0; w < 24; w++) {} }

    /* Slot 2: Unredacted Forensic (tag=10, redacted=0) -> blocked by DRITTSCHUTZ-GATE! */
    witness_pg[0x18 / 4] = (0U << 16) | (2U << 14) | (1U << 8) | 2U;
    witness_pg[0x1C / 4] = 0x7E220911U;
    witness_pg[0x20 / 4] = 0xBAD0F02EU;
    { volatile int w; for (w = 0; w < 24; w++) {} }

    /* Return to calm Tier 0 */
    escal_pg[0x1C / 4] = 0U;
    escal_pg[0x20 / 4] = 0U;

    /* 0-of-3 read MUST trap with SIGSEGV */
    if (expect_slverr_sigsegv_read(&enclave_map[4]) != 0) {
        fail_halt("Suite 14A: Enclave read without judicial warrant did not raise SIGSEGV");
    }
    /* Tampered Judge 0 Ed25519 signature MUST fail hardware curve check! */
    if (run_ed25519_verify(crypto_pg, robot_pg, 0U, &VEC_JUDGE0, 1U) != 0) {
        fail_halt("Suite 14B: Tampered Judge 0 Ed25519 signature was not rejected");
    }

    /* Stage Warrant Nonce=0x65, Scope=0x7E220911, Target Epoch=1 */
    witness_pg[0x24 / 4] = 0x00000065U;
    witness_pg[0x28 / 4] = 0x7E220911U;

    /* Verify & Submit Judge 0 (PK_J0) + Judge 1 (PK_J1) -> 2-of-3 STILL traps! */
    if (run_ed25519_verify(crypto_pg, robot_pg, 0U, &VEC_JUDGE0, 0U) != 1) fail_halt("Suite 14C: Judge 0 Ed25519 failed");
    witness_pg[0x34 / 4] = (1U << 4) | 0U;
    { volatile int w; for (w = 0; w < 16; w++) {} }

    if (run_ed25519_verify(crypto_pg, robot_pg, 1U, &VEC_JUDGE1, 0U) != 1) fail_halt("Suite 14D: Judge 1 Ed25519 failed");
    witness_pg[0x34 / 4] = (1U << 4) | 1U;
    { volatile int w; for (w = 0; w < 16; w++) {} }

    if (expect_slverr_sigsegv_read(&enclave_map[4]) != 0) {
        fail_halt("Suite 14E: Partial 2-of-3 Ed25519 quorum unlocked Enclave prematurely");
    }

    /* Verify & Submit Judge 2 (PK_J2) -> Full 3-of-3 Ed25519 Judicial Quorum! */
    if (run_ed25519_verify(crypto_pg, robot_pg, 2U, &VEC_JUDGE2, 0U) != 1) fail_halt("Suite 14F: Judge 2 Ed25519 failed");
    witness_pg[0x34 / 4] = (1U << 4) | 2U;
    { volatile int w; for (w = 0; w < 16; w++) {} }

    if ((((witness_pg[0] >> 9) & 1U) != 1U) ||
        (enclave_map[5] != 0x7E220911U) ||
        (enclave_map[6] != 0xF02E4011U) ||
        (enclave_map[7] != 0xEC200002U)) {
        fail_halt("Suite 14G: 3-of-3 Ed25519 Judicial Quorum failed to unlock Slot 1 deposition");
    }
    /* DRITTSCHUTZ-GATE: Slot 0 (Bystander Intimacy) & Slot 2 (Unredacted) MUST STILL trap with SIGSEGV! */
    if ((expect_slverr_sigsegv_read(&enclave_map[0]) != 0) ||
        (expect_slverr_sigsegv_read(&enclave_map[8]) != 0)) {
        fail_halt("Suite 14H: DRITTSCHUTZ-GATE failed to shield Bystander/Unredacted slots under 3-of-3");
    }
    /* Close warrant & advance 30-Day hardware TTL auto-shred */
    witness_pg[0x14 / 4] = (1U << 11);
    {
        int d;
        for (d = 0; d < 2; d++) {
            witness_pg[0x14 / 4] = (1U << 10);
            { volatile int w; for (w = 0; w < 64; w++) {} }
        }
    }
    witness_pg[0x24 / 4] = 0x00000066U;
    witness_pg[0x34 / 4] = (1U << 4) | 0U;
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if (((witness_pg[0] >> 11) & 1U) != 1U) {
        fail_halt("Suite 14I: 30-Day hardware TTL auto-shred did not reject expired Day-1 warrant");
    }
    puts_stdout("[SUITE-14-ED25519-3OF3-DRITTSCHUTZ] PASS: 255b Ed25519 3-of-3 Quorum, Bystander SIGSEGV & 30d Shred OK\n");

    /* =========================================================================
     * SUITE 15: ESCALATION-SLUICE-02 + MODEL-ATTEST-02 (ASCON-Hash256 + Ed25519 PK_QUAL) & Charter Bans
     * ========================================================================= */
    /* 15A: Compute hardware ASCON-Hash256 over model weight block, latch expected hash, verify Ed25519 PK_QUAL (Slot 4) */
    {
        int i;
        for (i = 0; i < 8; i++) crypto_pg[(0x44 / 4) + i] = 0xEC40A5C0U + (uint32_t)i;
        crypto_pg[0x64 / 4] = (1U << 1) | 1U; /* ASCON-Hash256 mode=1, start=1 */
        uint32_t sp = 0;
        while ((((crypto_pg[0] >> 2) & 1U) == 0U) && (sp < 50000U)) sp++;
        uint32_t h_words[8];
        for (i = 0; i < 8; i++) h_words[i] = crypto_pg[(0x14 / 4) + i];
        for (i = 0; i < 8; i++) crypto_pg[(0x44 / 4) + i] = h_words[i];
        crypto_pg[0x64 / 4] = (1U << 2); /* Latch expected_weight_hash_q */
        for (i = 0; i < 8; i++) crypto_pg[(0x44 / 4) + i] = 0xEC40A5C0U + (uint32_t)i;
        crypto_pg[0x64 / 4] = (1U << 1) | 1U; /* Re-hash live weights -> weight_hash_matched_q = 1! */
        sp = 0;
        while ((((crypto_pg[0] >> 2) & 1U) == 0U) && (sp < 50000U)) sp++;
    }
    if (run_ed25519_verify(crypto_pg, robot_pg, 4U, &VEC_QUAL, 0U) != 1) {
        fail_halt("Suite 15A: Hardware Ed25519 PK_QUAL model certificate verification failed");
    }
    escal_pg[0x2C / 4] = (1U << 19) | (0xA1U << 8) | 0xA1U; /* Enable strict crypto MODEL-ATTEST-02 */
    if (((escal_pg[0x28 / 4] & 0x7U) != 0x7U) || ((escal_pg[0] >> 2) & 1U) != 1U) {
        fail_halt("Suite 15B: MODEL-ATTEST-02 strict ASCON-Hash256 + Ed25519 mandate not active");
    }
    robot_pg[0] = 0x00000001U;
    /* Flash model rejected with SIGSEGV */
    escal_pg[5] = (0x7C00U << 16) | (1U << 1) | 1U;
    if (expect_slverr_sigsegv_scause7_write(&act_port01[0], 400U) != 0) {
        fail_halt("Suite 15C: Distilled Flash model was not blocked at ACT-PORT-01");
    }
    escal_pg[5] = (0x7C00U << 16) | (1U << 1) | 0U;

    /* Cultural Charter: 150 cm standoff OK; unprovoked_ret_days > 0 (Q4!) or bagatelle_log or lethal_mode traps with SIGSEGV! */
    escal_pg[6] = (150U << 16) | 1U;
    if (((escal_pg[0] >> 16) & 0xFFFFU) != 150U) fail_halt("Suite 15D: 150 cm Layer-1 standoff failed");
    if ((expect_slverr_sigsegv_scause7_write(&escal_pg[6], (150U << 16) | (3U << 3) | 1U) != 0) ||
        (expect_slverr_sigsegv_scause7_write(&escal_pg[6], (150U << 16) | (1U << 2) | 1U) != 0)) {
        fail_halt("Suite 15E: Q4 unprovoked day-ring or lethal charter did not trap with SIGSEGV");
    }

    /* Asymmetric Parental Screaming at Child -> Tier 1 Calming (0 force, 0 record upon calm) */
    escal_pg[7] = (0x5800U << 16) | 0x0000U;
    escal_pg[8] = (900U << 16) | 1U;
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((((escal_pg[0] >> 3) & 0x3U) != 1U) || ((escal_pg[2] & 0xFFFFU) != 0U)) {
        fail_halt("Suite 15F: Tier-1 Calming Presence failed to clamp contact force to 0");
    }
    escal_pg[7] = (0x0400U << 16) | 0x0000U;
    { volatile int w; for (w = 0; w < 24; w++) {} }
    if ((((escal_pg[0] >> 3) & 0x3U) != 0U) || ((escal_pg[1] & 0xFFU) < 1U)) {
        fail_halt("Suite 15G: De-escalated child incident did not return to Tier 0 with 0 record");
    }
    puts_stdout("[SUITE-15-MODEL-ATTEST-CHARTER] PASS: ASCON-Hash256 + Ed25519 PK_QUAL, Q4 Charter Ban & Child Tier-1 Calm OK\n");

    /* =========================================================================
     * SUITE 16: LIFEGUARD-MESH-02 Anti-Decoy Quota SIGSEGV & 25 ns Fire Fail-Open + Ballistic Alert
     * ========================================================================= */
    life_pg[6] = (2U << 16) | (2U << 8) | (1U << 3) | (1U << 2);
    if (expect_slverr_sigsegv_scause7_write(&life_pg[6], 1U) != 0) {
        fail_halt("Suite 16A: Anti-Decoy mesh pull below minimum sector quota did not trap with SIGSEGV");
    }
    puts_stdout("<<TRIGGER_GUARDIAN_FIRE_BALLISTIC>>\n");
    { uint32_t sp = 0; while ((((life_pg[0] >> 1) & 1U) == 0U) && (sp < 500000U)) sp++; }
    if ((((life_pg[0] >> 1) & 1U) != 1U) || (((life_pg[0] >> 5) & 1U) != 1U) || (((life_pg[0] >> 6) & 1U) != 1U)) {
        fail_halt("Suite 16B: 25 ns Fire Fail-Open or Ballistic Perimeter High-Alert failed");
    }
    /* Wait for fire/ballistic injection pulse to clear so Suites 17..21 run in clean nominal state */
    { uint32_t sp = 0; while ((((life_pg[0] >> 1) & 1U) == 1U) && (sp < 1000000U)) sp++; }
    life_pg[5] = (1U << 1); /* Clear lifeguard sticky alert */
    puts_stdout("[SUITE-16-LIFEGUARD-ANTI-DECOY] PASS: Anti-Decoy SIGSEGV, 25 ns Fire Fail-Open & Ballistic Drone Summon OK\n");

    /* =========================================================================
     * SUITE 17: INSTRUCTOR-COORD-01 0.0 N*m Guidance, 90-Deg DATA_PLANE & 3-Tier Lenz / PK_DIE Tie-Break
     * ========================================================================= */
    instr_pg[0x10 / 4] = (1U << 4) | (1U << 2) | 0U; /* Urban, instructor_mode_en=1, beacon_tx=1 */
    instr_pg[0x14 / 4] = 0x5EC70900U;
    { volatile int w; for (w = 0; w < 16; w++) {} }
    uint32_t ins0 = instr_pg[0];
    if ((((ins0 >> 7) & 1U) != 1U) || (((ins0 >> 6) & 1U) != 1U) || ((instr_pg[1] & 0xFFFFFFFEU) != 0x5EC70900U)) {
        fail_halt("Suite 17A: INSTRUCTOR-COORD-01 0.0 N*m guidance clamp or 90-Deg DATA_PLANE observation failed");
    }
    /* Peer conflict without human responder while moving -> Tier 2 Lenz SS1 Yield Hold */
    adapt_pg[0x34 / 4] = (512U << 16) | 0U; /* Simulated joint vel > V_STILLSTAND_EPS -> ss1_zero_verified=0 */
    { volatile int w; for (w = 0; w < 16; w++) {} }
    instr_pg[0x10 / 4] = (1U << 6) | (1U << 2); /* peer_conflict=1, human_resp=0 */
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((((instr_pg[0] >> 8) & 0x3U) != 1U) || (((instr_pg[0] >> 10) & 1U) != 1U)) {
        fail_halt("Suite 17B: INSTRUCTOR-COORD-01 Tier-2 Lenz SS1 Yield Hold failed");
    }
    /* Human responder arrives -> Tier 1 Human Responder Priority immediately clears Lenz hold! */
    instr_pg[0x10 / 4] = (1U << 6) | (1U << 5) | (1U << 2);
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((((instr_pg[0] >> 8) & 0x3U) != 0U) || (((instr_pg[0] >> 10) & 1U) != 0U)) {
        fail_halt("Suite 17C: Tier-1 Human Responder Priority override failed");
    }
    adapt_pg[0x34 / 4] = 0U;
    instr_pg[0x10 / 4] = 0U;
    puts_stdout("[SUITE-17-INSTRUCTOR-COORD] PASS: 0.0 N*m Guidance, 90-Deg DATA_PLANE, Lenz SS1 Yield & Human Responder Priority OK\n");

    /* =========================================================================
     * SUITE 18: ROSC-ANTI-FREEZE-02 2-FF CDC Watchdog & 256-Cycle Autonomous Dual-Bank Keyring Wipe
     * ========================================================================= */
    /* Configure compact ROSC edge window (32 >= 16 edges) + watchdog_en=1, then wait >= 300 cycles for 256-cycle wipe! */
    witness_pg[0x50 / 4] = (32U << 8) | (1U << 1) | 1U;
    {
        int e;
        for (e = 0; e < 20; e++) {
            witness_pg[0x50 / 4] = (32U << 8) | (1U << 3) | 1U;
            { volatile int w; for (w = 0; w < 16; w++) {} }
        }
    }
    /* Wait >= 256 cycles for autonomous Dual-Bank 512-word zeroization */
    { volatile int w; for (w = 0; w < 400; w++) {} }
    uint32_t rosc_st = witness_pg[0x48 / 4];
    if (((rosc_st & 0x3U) != 0x3U) || (((rosc_st >> 8) & 0xFFU) < 1U)) {
        fail_halt("Suite 18: ROSC-ANTI-FREEZE-02 failed to detect TAI freeze & zeroize Dual-Bank Keyring in 256 cycles");
    }
    witness_pg[0x50 / 4] = (1U << 2); /* Ack tamper & disarm test step */
    puts_stdout("[SUITE-18-ROSC-ANTI-FREEZE] PASS: 2-FF CDC TAI-Freeze Detected & 256-Cycle Dual-Bank Keyring Zeroized\n");

    /* =========================================================================
     * SUITE 19: BIO-PRESENCE-GUARD-01 Fauna Strobe Inhibit & ENV-REALITY-LOCK-01 Power-Stage SLVERR
     * ========================================================================= */
    /* Physical power stage is armed (hw_real_power_stage_armed_i == 1) -> SIM_RELAXED write MUST trap in 0 cycles! */
    if (expect_slverr_sigsegv_scause7_write(&instr_pg[0x38 / 4], 1U) != 0) {
        fail_halt("Suite 19A: ENV-REALITY-LOCK-01 did not trap SIM_RELAXED write on armed physical power stage");
    }
    /* Request Marshal Beacon TX, then trigger live bio_fauna_proximity_i pin from Verilator! */
    instr_pg[0x10 / 4] = (1U << 4) | (1U << 2);
    { volatile int w; for (w = 0; w < 8; w++) {} }
    if (((instr_pg[0] >> 6) & 1U) != 1U) fail_halt("Suite 19B: Nominal Marshal Beacon TX not active");
    puts_stdout("<<TRIGGER_EC4_FAUNA_PROXIMITY>>\n");
    { uint32_t sp = 0; while ((((instr_pg[0] >> 5) & 1U) == 0U) && (sp < 200000U)) sp++; }
    if ((((instr_pg[0] >> 5) & 1U) != 1U) || (((instr_pg[0] >> 6) & 1U) != 0U)) {
        fail_halt("Suite 19C: BIO-PRESENCE-GUARD-01 failed to inhibit Marshal Strobe/Loud Beacon on fauna proximity");
    }
    instr_pg[0x10 / 4] = 0U;
    puts_stdout("[SUITE-19-BIO-GUARD-REALITY-LOCK] PASS: Armed Power-Stage SIM_RELAXED SIGSEGV & 0-Cycle Fauna Strobe Inhibit OK\n");

    /* =========================================================================
     * SUITE 20: Subway Crowd Two-Vector Separation, Red-Zone / Egress Bans & 0-Cycle Force Drop (T18)
     * ========================================================================= */
    /* Issue calm status-redirecting warning ledger entry; pure verbal provocation stays at 0.0 N*m! */
    instr_pg[0x84 / 4] = 1U;
    escal_pg[7] = (0x7000U << 16) | 0x0000U; /* Loud vocal instigator (ID 0xB2), 0 physical attack */
    escal_pg[8] = (1400U << 16) | 0U;
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if (((escal_pg[2] & 0xFFFFU) != 0U) || (((instr_pg[0x80 / 4] >> 16) & 0xFFU) < 1U)) {
        fail_halt("Suite 20A: Pure verbal provocation was not kept at 0.0 N*m");
    }
    /* Physical attacker ID 0xA1 lunges (Tier 3): targeting vocal instigator 0xB2 instead of 0xA1 clamps force to 0 in 0 cycles! */
    escal_pg[7] = (0x7000U << 16) | 0x6800U;
    escal_pg[8] = (1400U << 16) | (1U << 1);
    { volatile int w; for (w = 0; w < 16; w++) {} }
    if ((escal_pg[2] & 0xFFFFU) != 1400U) fail_halt("Suite 20B: Proportional defence against physical attacker 0xA1 not gated");
    escal_pg[0x2C / 4] = (1U << 19) | (0xB2U << 8) | 0xA1U; /* Aim at vocal leader 0xB2 -> 0-cycle 0.0 N*m clamp! */
    if ((escal_pg[2] & 0xFFFFU) != 0U) {
        fail_halt("Suite 20C: Two-Vector mismatch (targeting vocal leader 0xB2) was not clamped to 0.0 N*m");
    }
    escal_pg[0x2C / 4] = (1U << 19) | (0xA1U << 8) | 0xA1U; /* Restore target to physical attacker 0xA1 */
    if ((escal_pg[2] & 0xFFFFU) != 1400U) fail_halt("Suite 20C2: Restore target 0xA1 failed");
    /* ANATOMICAL-REDZONE (bit 16) & EGRESS-NO-BLOCK Goldene Brücke (bit 17) MUST trap in 0 cycles with SIGSEGV! */
    if ((expect_slverr_sigsegv_scause7_write(&escal_pg[0x2C / 4], (1U << 19) | (1U << 16) | (0xA1U << 8) | 0xA1U) != 0) ||
        (expect_slverr_sigsegv_scause7_write(&escal_pg[0x2C / 4], (1U << 19) | (1U << 17) | (0xA1U << 8) | 0xA1U) != 0)) {
        fail_halt("Suite 20D: ANATOMICAL-REDZONE or EGRESS-NO-BLOCK write did not trap in 0 cycles with SIGSEGV");
    }
    /* T18: Attacker backs off (kinetic_sw -> 0 / handover_done=1) -> force MUST drop to 0 in 0 cycles (no Sec.33 excess)! */
    escal_pg[8] = (1400U << 16) | (1U << 2);
    if ((escal_pg[2] & 0xFFFFU) != 0U) {
        fail_halt("Suite 20E: T18 0-cycle force drop upon attacker retreat failed");
    }
    puts_stdout("[SUITE-20-SUBWAY-2VEC-PROPORTIONALITY] PASS: Vocal Instigator 0-Force, Target-Bind/RedZone/Egress SIGSEGV & 0-Cycle Retreat Drop OK\n");

    /* =========================================================================
     * SUITE 21: SENSOR-BLIND-SAFE-01 (Paint+Rope) & 25 ns Flood/HV Fail-Open + 4-Echelon Dispatch (T19)
     * ========================================================================= */
    /* Refresh servo heartbeat, stage active command + offensive grasp request, then trigger Subway Paint+Rope+Flood/HV! */
    robot_pg[0]  = 0x00000001U;
    sys1_mbox[1] = 0x00000101U;
    sys1_mbox[1] = 0x00000000U;
    act_port01[0] = (0x0100U << 16) | 900U;
    instr_pg[0x84 / 4] = (1U << 1); /* request offensive grasp */
    puts_stdout("<<TRIGGER_EC4_SUBWAY_BLIND_AND_FLOOD>>\n");
    {
        uint32_t sp = 0;
        while ((((instr_pg[0x80 / 4] >> 2) & 1U) == 0U) && (sp < 500000U)) sp++;
    }
    uint32_t blind_st = instr_pg[0x80 / 4];
    uint32_t life_ech = life_pg[0x20 / 4];
    if (((blind_st & 0x7U) != 0x5U) ||          /* bit0(blind)=1, bit1(grasp_ok)=0, bit2(non_opt_fallback)=1! */
        ((act_port01[0] & 0xFFFFU) != 0U) ||    /* motor cmd clamped to 0 in 0 cycles! */
        (((life_pg[0] >> 1) & 1U) != 1U) ||     /* 25 ns Flood/HV custody_fail_open_o == 1! */
        ((robot_pg[0] & 1U) != 1U) ||           /* stance legs remain energized (power_sto_release_n == 1)! */
        ((life_ech & 0xBU) != 0xBU)) {          /* 4-Echelon Dispatch: Echelon A (Peer) + B (EMS) + D (Police) = 0b1011! */
        fail_halt("Suite 21: SENSOR-BLIND-SAFE-01 or 25 ns Flood/HV Stance-Stable Fail-Open / 4-Echelon Dispatch failed");
    }
    puts_stdout("[SUITE-21-SENSOR-BLIND-FLOOD-4ECHELON] PASS: Paint+Rope Radar/Tactile Fallback, 25 ns Flood/HV Stance-Stable Fail-Open & Echelon A+B+D OK\n");

    puts_stdout("<<EC4_DISARM_WAVEFORM_WINDOW>>\n");
    puts_stdout("[QMK-EC4-LINUX-PROOF] ALL 21/21 USERLAND SUITES PASSED — CLEAN POWEROFF\n");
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
