<img src="icon.png" alt="drawing" width="200"/>

# Lupa ⎯ Semantic search image gallery

Lupa is an open source image gallery for Windows and Linux with a focus on natural language search and local computing.

## Features

- Everything runs completely locally: photos never leave your computer
- Use natural language to look for photos on your drive
- Face detection and encoding
- Automatic face grouping to assist naming
- Modern UI designed with Qt. No local web servers. No docker containers

## Downloads

You can download and install the program directly from the links below:
- [Windows x64 Installer (.exe)](https://github.com/lucasolip/Lupa/releases/download/v1.0.0/Lupa_Windows_x64_Setup.exe)
- [Windows x64 Portable (.zip)](https://github.com/lucasolip/Lupa/releases/download/v1.0.0/Lupa_Windows_x64_Portable.zip)
- [Linux x64 Portable (.zip)](https://github.com/lucasolip/Lupa/releases/download/v1.0.0/Lupa_Linux_x64_Portable.tar.gz)

You can also visit the [Releases page](https://github.com/lucasolip/Lupa/releases/latest) or [build it from source](#building-from-source). 

## Building from source

To build the binaries from source, we will use [conda](https://www.anaconda.com/download). Install Anaconda or Miniconda if you haven't yet, open a conda prompt and run the following commands:

```bash
git clone https://github.com/lucasolip/Lupa.git
cd Lupa
conda create --file environment.yaml
conda activate Lupa
nuitka main.py
```

An executable file will be generated under _/bin/main.dist_.

You can also use the venv module instead of conda if you prefer. Clone the repo like above and run:

```bash
python -m venv Lupa_env
cd ./Lupa_env/Scripts
activate
pip install -r requirements.txt
pip install --force-reinstall onnxruntime-directml
nuitka main.py
```

Or for Linux:
```bash
python -m venv Lupa_env
source ./Lupa_env/bin/activate
pip install -r requirements.txt
pip install --force-reinstall onnxruntime-gpu
nuitka main.py
```

**_Note_**: If building for Linux change the ```onnxruntime``` library in _environment.yaml_ from directml to the version that better suits your hardware. DirectML is an acceleration library for Windows DirectX only and ```onnxruntime-gpu``` depends on the availability of a CUDA GPU.

### Compiling SigLip2

To compile the semantic encoder model you will first need to install ```torch``` and ```transformers``` libraries to download the model from HuggingFace. Then, we will convert it to ONNX format for deployment. Install  ```optimum```, ```onnxruntime``` and then run the included command line tool to convert the model from torch to ONNX:

```bash
conda install torch transformers onnxruntime optimum
optimum-cli export onnx --model google/siglip2-base-patch16-224 models/
```

The ONNX model, along with the tokenizer and config files will be generated under the models folder.

## Future work

### Features
- [ ] Implement search by metadata (by filename, date, location...)
- [ ] Find repeated photos
- [ ] Move photos between folders
- [ ] Allow the user to use different encoding models
### Optimization
- [ ] Remove insightface dependency
- [ ] Parallelize disk image loading while encoding
- [ ] Implement paging and lazy loading for huge folders