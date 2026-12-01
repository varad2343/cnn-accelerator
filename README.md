# CNN Accelerator in Verilog

![cnn-accelerator technical overview](docs/figure.jpg)

**Subject: Machine Learning and Computer Vision**

Digit recognition network trained in NumPy, quantised to 8-bit and implemented as a Verilog inference engine.

## Results
- Hardware scores equal the integer model on all 450 test images
- 362 clock cycles per image
- 97.6 % accuracy in floating point and 8-bit for the hardware seed

User guide: [docs/User_Guide.pdf](docs/User_Guide.pdf).

## Run
Needs Icarus Verilog.
```bash
pip install -r requirements.txt
python run.py
python run.py --experiments
```

## Limitations
RTL simulation only; not synthesized. 8x8 images.
