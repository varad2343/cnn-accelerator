// Streams every test image through the accelerator and compares all ten scores with the integer model.
`timescale 1ns/1ps
module tb_cnn;
`include "count.vh"                     // COUNT
    reg clk = 0, rst = 1, we = 0, start = 0;
    reg [5:0] waddr = 0;
    reg [4:0] wdata = 0;
    wire done;
    wire [3:0] digit;
    reg [4:0]  pixels [0:COUNT*64-1];
    reg [31:0] scores [0:COUNT*10-1];
    reg [3:0]  labels [0:COUNT-1];
    integer n, i, errors = 0, correct = 0, cycles, total = 0;

    cnn dut (.clk(clk), .rst(rst), .we(we), .waddr(waddr), .wdata(wdata), .start(start), .done(done), .digit(digit));
    always #5 clk = ~clk;

    initial begin
        $readmemh("pixels.hex", pixels);
        $readmemh("scores.hex", scores);
        $readmemh("labels.hex", labels);
        repeat (3) @(negedge clk);
        rst = 0;
        for (n = 0; n < COUNT; n = n + 1) begin
            for (i = 0; i < 64; i = i + 1) begin
                @(negedge clk); we = 1; waddr = i; wdata = pixels[n*64 + i];
            end
            @(negedge clk); we = 0; start = 1;
            @(negedge clk); start = 0;
            cycles = 1;
            while (!done && cycles < 5000) begin @(negedge clk); cycles = cycles + 1; end
            total = total + cycles;
            for (i = 0; i < 10; i = i + 1)
                if (dut.acc[i] !== $signed(scores[n*10 + i])) errors = errors + 1;
            if (!done) errors = errors + 1;
            if (digit === labels[n]) correct = correct + 1;
        end
        $display("images %0d correct %0d cycles_per_image %0d", COUNT, correct, total / COUNT);
        if (errors == 0) $display("ALL TESTS PASSED");
        else $display("FAILED: %0d score mismatches", errors);
        $finish;
    end
endmodule
