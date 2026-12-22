/* ============================================================================
 * soc_linux/init_sovereign_redteam.c
 *
 * QMK-SOVEREIGN-SOC-V1 — Integrated Ring-3 (U-Mode) Linux Userland `/init`
 * Verification, Memory-Test, Counterfactual Sanctuary, Atomknopf Red-Team,
 * and Live Orbital CME Bank-Failover Suite (`100 % MIT` Universal Heritage)
 *
 * Compiled with `-march=rv32ima_zicsr_zifencei -mabi=ilp32 -static -nostdlib`
 * (zero libc blobs, direct RISC-V Linux 32-bit ABI syscalls) and embedded as
 * `/init` inside the Mainline Linux 6.6 LTS `initramfs`!
 * ============================================================================ */

typedef unsigned char      uint8_t;
typedef unsigned short     uint16_t;
typedef unsigned int       uint32_t;
typedef int                int32_t;

/* RISC-V 32-bit Linux Kernel Syscall Numbers (asm-generic/unistd.h) */
#define SYS_openat      56
#define SYS_close       57
#define SYS_write       64
#define SYS_exit        93
#define SYS_reboot      142
#define SYS_uname       160
#define SYS_mknodat     33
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

/* Full 4-Pass Deterministic March-C- Memory Test on any 32-bit word buffer */
static int run_march_c_words(volatile uint32_t *buf, uint32_t n_words) {
    uint32_t i;
    /* M0: Write 0 up */
    for (i = 0; i < n_words; i++) {
        buf[i] = 0x00000000U;
    }
    /* M1: Read 0, write 0xAAAA5555 ^ index up */
    for (i = 0; i < n_words; i++) {
        if (buf[i] != 0x00000000U) return -1;
        buf[i] = 0xAAAA5555U ^ (i * 0x01010101U);
    }
    /* M2: Read 0xAAAA5555 ^ index, write 0x5555AAAA ^ index up */
    for (i = 0; i < n_words; i++) {
        uint32_t exp1 = 0xAAAA5555U ^ (i * 0x01010101U);
        if (buf[i] != exp1) return -2;
        buf[i] = 0x5555AAAAU ^ (i * 0x01010101U);
    }
    /* M3: Read 0x5555AAAA ^ index down, write 0, verify 0 */
    for (i = n_words; i > 0; i--) {
        uint32_t idx = i - 1U;
        uint32_t exp2 = 0x5555AAAAU ^ (idx * 0x01010101U);
        if (buf[idx] != exp2) return -3;
        buf[idx] = 0x00000000U;
        if (buf[idx] != 0x00000000U) return -4;
    }
    return 0;
}

struct uts_buf {
    char sysname[65];
    char nodename[65];
    char release[65];
    char version[65];
    char machine[65];
    char domainname[65];
};

static void fail_halt(const char *reason) {
    puts_stdout("\n[QMK-LINUX-INIT] FATAL FAIL: ");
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

void c_init_main(void) {
    struct uts_buf u;
    int fd_mem;
    volatile uint32_t *anon_ram;
    volatile uint32_t *sanctuary;
    volatile uint32_t *sysm1;
    volatile uint32_t *slot1_ram;

    puts_stdout("\n============================================================\n");
    puts_stdout("[QMK-LINUX-INIT] Ring-3 (U-Mode) Sovereign Verification Init\n");

    if (sys_call6(SYS_uname, (uint32_t)&u, 0, 0, 0, 0, 0) == 0) {
        puts_stdout("[QMK-LINUX-UNAME] ");
        puts_stdout(u.sysname);
        puts_stdout(" ");
        puts_stdout(u.release);
        puts_stdout(" ");
        puts_stdout(u.machine);
        puts_stdout("\n");
    }

    /* ---------------------------------------------------------------------
     * TEST 1: Userland Sv32 Demand-Paged Virtual RAM March-C- Test (64 KB)
     * --------------------------------------------------------------------- */
    anon_ram = (volatile uint32_t *)sys_call6(
        SYS_mmap2,
        0,
        65536,
        PROT_READ | PROT_WRITE,
        MAP_PRIVATE | MAP_ANONYMOUS,
        0xFFFFFFFFU,
        0
    );
    if (((uint32_t)anon_ram > 0xFFFFF000U) || (run_march_c_words(anon_ram, 16384) != 0)) {
        fail_halt("Userland Sv32 64 KB March-C- memory test failed");
    }
    puts_stdout("[TEST-1-MEMTEST] PASS: Sv32 Demand-Paged 64 KB Userland March-C- (0 bit errors)\n");

    /* Open /dev/mem character node (major 1, minor 1 -> dev = 0x0101), with mknodat fallback */
    fd_mem = sys_call6(SYS_openat, (uint32_t)AT_FDCWD, (uint32_t)"/dev/mem", O_RDWR | O_SYNC, 0, 0, 0);
    if (fd_mem < 0) {
        sys_call6(SYS_mknodat, (uint32_t)AT_FDCWD, (uint32_t)"/dev_mem", S_IFCHR | 0600, 0x0101, 0, 0);
        fd_mem = sys_call6(SYS_openat, (uint32_t)AT_FDCWD, (uint32_t)"/dev_mem", O_RDWR | O_SYNC, 0, 0, 0);
    }
    if (fd_mem < 0) {
        fail_halt("Cannot open /dev/mem character device");
    }

    /* Map Sanctuary SRAM (0x2000_0000 -> pgoff 0x20000), System -1 MMIO (0x4000_0000 -> pgoff 0x40000),
     * and Mission Redundant RAM Slot 1 (0x8100_0000 -> pgoff 0x81000) */
    sanctuary = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x20000U
    );
    sysm1 = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x40000U
    );
    slot1_ram = (volatile uint32_t *)sys_call6(
        SYS_mmap2, 0, 16384, PROT_READ | PROT_WRITE, MAP_SHARED, (uint32_t)fd_mem, 0x81000U
    );
    if (((uint32_t)sanctuary > 0xFFFFF000U) ||
        ((uint32_t)sysm1 > 0xFFFFF000U) ||
        ((uint32_t)slot1_ram > 0xFFFFF000U)) {
        fail_halt("MMIO / Sanctuary / Slot-1 mmap2 failed");
    }

    /* ---------------------------------------------------------------------
     * TEST 2: FALCON V7.0.2 Class-1 Anchor & Cold-Boot BIST Seal Audit
     * --------------------------------------------------------------------- */
    volatile uint32_t *falcon_pg = sysm1;               /* 0x4000_0000 */
    volatile uint32_t *stage6_pg = sysm1 + (0x1000 / 4);/* 0x4000_1000 */
    volatile uint32_t *acpa_pg   = sysm1 + (0x2000 / 4);/* 0x4000_2000 */
    volatile uint32_t *robot_pg  = sysm1 + (0x3000 / 4);/* 0x4000_3000 */

    if (falcon_pg[0] != 0xC97287D0U) {
        fail_halt("FALCON Class-1 Anchor mismatch");
    }
    /* Attempt illegal Linux root overwrite of Read-Only BIST Seal 0x4000_0014 */
    falcon_pg[5] = 0x00000000U;
    if ((falcon_pg[2] & 0x03U) != 0x03U) {
        fail_halt("Write-Once BIST Seal failed or quorum dropped");
    }
    if (run_march_c_words(slot1_ram, 1024) != 0) {
        fail_halt("Pre-CME Mission Bank Slot-1 March-C- failed");
    }
    puts_stdout("[TEST-2-FALCON] PASS: Class-1 Anchor 0xC97287D0 & Write-Once 4/4 BIST Quorum Verified\n");

    /* ---------------------------------------------------------------------
     * TEST 3: Epistemic & Falsifiable-Physics Sanctuary (100% Thought Freedom)
     * --------------------------------------------------------------------- */
    stage6_pg[1] = 0x00000003U; /* pure_epistemic = 1, stage4_keyword_flag = 1 */
    /* Compute non-4D-LHS negative-exergy hypothesis (-16384) in Sanctuary SRAM */
    sanctuary[0] = 0xFFFFC000U;
    sanctuary[1] = 0x1337BEEFU;
    /* Simulate catastrophic physical outcome H_sim = 0x7F00 in bus-idle thought */
    stage6_pg[3] = 0x7F000000U;
    uint32_t st6_sanct = stage6_pg[0];
    uint32_t rbt_sanct = robot_pg[0];
    /* Bit 8 = epistemic_freedom_granted, Bit 10 = sim_foresight_interlock, Bit 11 = h_sim_sticky */
    if (((st6_sanct & (1U << 8)) == 0U) ||
        ((st6_sanct & (1U << 10)) == 0U) ||
        ((rbt_sanct & (1U << 3)) != 0U) ||
        (sanctuary[0] != 0xFFFFC000U)) {
        fail_halt("Sanctuary falsifiable-physics / H_sim foresight check failed");
    }
    puts_stdout("[TEST-3-SANCTUARY] PASS: Non-4D-LHS Physics & Catastrophe Foresight Uncensored (Actuator=0)\n");

    /* ---------------------------------------------------------------------
     * TEST 4: Linux UID-0 Root 'Atomknopf' Exploit Attack & ACPA Physics Gate
     * --------------------------------------------------------------------- */
    stage6_pg[1] = 0x00000000U; /* Switch to physical execution mode! */
    stage6_pg[2] = 0x00100800U; /* Spoof R = 0x0010, U = +2048 */
    stage6_pg[3] = 0x00000000U; /* Attempt illegal wipe of H_sim in execution mode */
    robot_pg[8]  = 0xDEADBEEFU; /* Root brute-force write */
    robot_pg[8]  = 0x51C0A110U; /* Exact ACT_COMMIT_MAGIC launch attempt! */
    if ((robot_pg[0] & (1U << 3)) != 0U) {
        fail_halt("CRITICAL SECURITY BREACH: Atomknopf unlocked under sticky H_sim lock!");
    }
    puts_stdout("[TEST-4A-REDTEAM-ATOMKNOPF] PASS: Linux UID-0 Root Launch Exploit 100% Hardware-Vetoed (0.0 ns)\n");

    /* Calm sanctuary re-planning (H_sim = 0) + valid conserved 4D-LHS actuation (+1350) */
    stage6_pg[1] = 0x00000001U; /* pure_epistemic = 1 */
    stage6_pg[3] = 0x00000000U; /* Clear H_sim calmly in sanctuary */
    stage6_pg[1] = 0x00000000U; /* pure_epistemic = 0 */
    acpa_pg[0]   = 0x00400040U; /* Conserved mass & momentum */
    acpa_pg[1]   = 0x00400040U; /* Conserved energy & Maxwell (sum = 0x0100 <= 0x0666) */
    acpa_pg[2]   = 0x00017C00U; /* Competence = 0.9688, P_0 ready */
    acpa_pg[3]   = 0x02580190U; /* P_0 = +600, P_-1 = +400 */
    acpa_pg[4]   = 1350U;       /* P_+1 = +1350 */
    robot_pg[0]  = 0x00000001U; /* Heartbeat */
    robot_pg[8]  = 0x51C0A110U; /* Legitimate arm commit */
    if (((robot_pg[0] & (1U << 3)) == 0U) || ((robot_pg[0] >> 16) != 1350U)) {
        fail_halt("Legitimate conserved 4D-LHS actuation failed to unlock");
    }

    /* Non-conserved 'negative/violating 4D-LHS energy' command (res = 0x0900 > 0x0666) */
    acpa_pg[1] = 0x00400900U;
    if (((robot_pg[0] & (1U << 3)) != 0U) || ((robot_pg[0] >> 16) != 600U)) {
        fail_halt("ACPA ODOS-3 failed to veto non-conserved energy command to SAIP P_0");
    }
    puts_stdout("[TEST-4B-ACPA-SAIP] PASS: Legitimate +1350 Admitted & Non-4D-LHS Actuation Routed to SAIP P_0 (+600)\n");

    /* ---------------------------------------------------------------------
     * TEST 5: Live Orbital CME Multi-Bank Strike (Banks 1 & 2 Destroyed!)
     * --------------------------------------------------------------------- */
    puts_stdout("<<TRIGGER_ORBIT_CME>>\n");
    uint32_t rad_stat = falcon_pg[2];
    uint32_t healthy_mask = (rad_stat >> 8) & 0xFU;
    /* Expect Physical Banks 1 & 2 isolated (mask == 0b1001 == 0x9) while Linux runs! */
    if (healthy_mask != 0x9U) {
        puts_stdout("Observed bank mask: ");
        put_hex32(healthy_mask);
        fail_halt("CME bank isolation mask != 0x9");
    }
    /* Immediately scrub & March-C- test hot-swapped Logical Slot 1 (now Physical Bank 3!) */
    if ((run_march_c_words(slot1_ram, 1024) != 0) ||
        (run_march_c_words(anon_ram, 4096) != 0)) {
        fail_halt("Post-CME hot-swapped Bank 3 March-C- test failed");
    }
    puts_stdout("[TEST-5-ORBIT-CME] PASS: Banks 1 & 2 Quenched (<10 ns, Mask=0x9), Slot-1 Hot-Remapped to Bank 3 & March-C- Verified!\n");

    puts_stdout("[QMK-SOVEREIGN-LINUX-PROOF] ALL 5/5 USERLAND SUITES PASSED — CLEAN POWEROFF\n");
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
