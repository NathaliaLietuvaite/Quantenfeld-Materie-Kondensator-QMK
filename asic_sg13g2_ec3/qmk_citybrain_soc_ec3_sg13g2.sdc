# =============================================================================
# asic_sg13g2_ec3/qmk_citybrain_soc_ec3_sg13g2.sdc
#
# QMK-CITYBRAIN-ADAPT-SOC-V3 (Chip EC3, Gate 38C) — Multi-Corner Signoff Timing Constraints
# Target Process: IHP SG13G2 130 nm BiCMOS / Open-PDK
#   - PnR Over-Constraint : 10.0 ns (100.0 MHz)
#   - typ_1p20V_25C       : 12.0 ns (83.33 MHz Signoff, WNS = 0.0 ns) + f_max
#   - fast_1p32V_m40C     : 12.0 ns (-40 C Hold Signoff, WNS = 0.0 ns)
#   - slow_1p08V_125C     : 20.0 ns (+125 C 50.0 MHz Orbital Signoff, WNS = 0.0 ns)
# =============================================================================

set clk_name core_clk
set clk_port_name clk_100m

if {[info exists ::env(QMK_CLK_PERIOD_NS)] && $::env(QMK_CLK_PERIOD_NS) ne ""} {
    set clk_period $::env(QMK_CLK_PERIOD_NS)
} else {
    set clk_period 10.0
}

set clk_port [get_ports $clk_port_name]
create_clock -name $clk_name -period $clk_period $clk_port

set non_clock_inputs [lsearch -inline -all -not -exact [all_inputs] $clk_port]
set_input_delay  [expr $clk_period * 0.10] -clock $clk_name $non_clock_inputs
set_output_delay [expr $clk_period * 0.10] -clock $clk_name [all_outputs]

set_driving_cell -lib_cell sg13g2_buf_4 -pin X $non_clock_inputs
set_load 0.02 [all_outputs]

set_clock_uncertainty 0.15 [get_clocks $clk_name]
set_max_fanout 24 [current_design]
