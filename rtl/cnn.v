// CNN inference engine: 3x3 convolution (9 parallel MACs) -> ReLU/shift -> 2x2 max pool -> dense (10 MACs).
`timescale 1ns/1ps
module cnn (
    input  wire       clk,
    input  wire       rst,
    input  wire       we,
    input  wire [5:0] waddr,
    input  wire [4:0] wdata,        // pixel 0..16
    input  wire       start,
    output reg        done,
    output reg  [3:0] digit
);
`include "params.vh"                // SHIFT
    reg        [4:0]  img [0:63];
    reg signed [7:0]  wc  [0:71];
    reg signed [31:0] bc  [0:7];
    reg signed [7:0]  wd  [0:719];
    reg signed [31:0] bd  [0:9];
    reg        [7:0]  pool [0:71];
    reg signed [31:0] acc [0:9];

    initial begin
        $readmemh("wc.hex", wc);
        $readmemh("bc.hex", bc);
        $readmemh("wd.hex", wd);
        $readmemh("bd.hex", bd);
    end

    localparam IDLE = 2'd0, CONV = 2'd1, DENSE = 2'd2, PICK = 2'd3;
    reg [1:0] state;
    reg [2:0] f, r, c;
    reg [6:0] n;
    integer i, j, k;

    // convolution output for filter f at (r, c)
    reg signed [31:0] sum;
    always @* begin
        sum = bc[f];
        for (i = 0; i < 3; i = i + 1)
            for (j = 0; j < 3; j = j + 1)
                sum = sum + wc[f*9 + i*3 + j] * $signed({1'b0, img[(r+i)*8 + c + j]});
    end
    wire signed [31:0] shifted = sum >>> SHIFT;
    wire [7:0] act = (sum <= 0) ? 8'd0 : (shifted > 255) ? 8'd255 : shifted[7:0];
    wire [6:0] pidx = f*9 + (r >> 1)*3 + (c >> 1);
    wire       first = !r[0] && !c[0];          // first visit of a pooling window

    reg signed [31:0] best;
    reg [3:0] arg;
    always @* begin
        best = acc[0]; arg = 0;
        for (k = 1; k < 10; k = k + 1)
            if (acc[k] > best) begin best = acc[k]; arg = k; end
    end

    integer m;
    always @(posedge clk) begin
        if (we && state == IDLE) img[waddr] <= wdata;
        if (rst) begin
            state <= IDLE; done <= 0; digit <= 0; f <= 0; r <= 0; c <= 0; n <= 0;
        end else begin
            done <= 0;
            case (state)
                IDLE: if (start) begin state <= CONV; f <= 0; r <= 0; c <= 0; end
                CONV: begin
                    if (first || act > pool[pidx]) pool[pidx] <= act;
                    if (c != 5) c <= c + 1;
                    else begin
                        c <= 0;
                        if (r != 5) r <= r + 1;
                        else begin
                            r <= 0;
                            if (f != 7) f <= f + 1;
                            else begin
                                state <= DENSE; n <= 0;
                                for (m = 0; m < 10; m = m + 1) acc[m] <= bd[m];
                            end
                        end
                    end
                end
                DENSE: begin
                    for (m = 0; m < 10; m = m + 1)
                        acc[m] <= acc[m] + wd[m*72 + n] * $signed({1'b0, pool[n]});
                    if (n == 71) state <= PICK; else n <= n + 1;
                end
                PICK: begin digit <= arg; done <= 1; state <= IDLE; end
            endcase
        end
    end
endmodule
