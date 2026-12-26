// =============================================================================
// rtl/soc_ec4/ec4_rosc_ring5_cell.sv
// Free-running 5-stage sg13g2 inverter ring cell (keep_hierarchy, dont_touch)
// =============================================================================
`default_nettype none
`timescale 1ns / 1ps

(* keep_hierarchy = "yes", dont_touch = "yes" *)
module ec4_rosc_ring5_cell (
    input  wire en_i,
    input  wire sim_osc_toggle_i,
    output wire rosc_raw_o
);
`ifdef SYNTHESIS
    (* keep = "true", dont_touch = "yes" *) wire n0_w;
    (* keep = "true", dont_touch = "yes" *) wire n1_w;
    (* keep = "true", dont_touch = "yes" *) wire n2_w;
    (* keep = "true", dont_touch = "yes" *) wire n3_w;
    (* keep = "true", dont_touch = "yes" *) wire n4_w;

    assign n0_w       = ~(en_i & (n4_w ^ sim_osc_toggle_i));
    assign n1_w       = ~n0_w;
    assign n2_w       = ~n1_w;
    assign n3_w       = ~n2_w;
    assign n4_w       = ~n3_w;
    assign rosc_raw_o = n4_w;
`else
    assign rosc_raw_o = en_i & sim_osc_toggle_i;
`endif
endmodule

`default_nettype wire
