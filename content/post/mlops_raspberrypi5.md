---
title: "MLOps on a Raspberry Pi 5: MLflow, Docker, and VS Code from an iPad"
date: 2025-02-23
draft: false
description: "A setup guide for using a Raspberry Pi 5 as an MLOps development machine, reached from an iPad."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "docker", "vscode"]
---


One of the tools I use most for practicing **MLOps**, both for designing pipelines and APIs (for inference), is the **Raspberry Pi**. Today, I spent several hours trying to install **Visual Studio Code** to complement my **iPad Pro** as a development tool.

## **Why this setup?** 🤔

- Improve programming skills—I am a big fan of using **Weights & Biases (W&B)** to monitor the resource usage of each service I create.
- Using the **Raspberry Pi as a server** allows me to test **Edge computing** deployments.
- For **scalable prototype development**, it’s a great way to test artifacts and the **lifecycle of models**.
- When designing a model from **hyperparameters**, it helps me fine-tune **grid search** or **Bayesian methods** efficiently to optimize experimentation.
- Running **MLflow on Edge computing** enables **optimization** in model registry and updates.
- **Using Docker** helps ensure **clean code** before committing changes.

There are many more reasons, but these are the main ones. Now, how do you set up **Raspberry Pi** to unlock its full power for MLOps?

---

## **🔧 Setting Up Raspberry Pi for MLOps**
First, install the **Raspberry Pi OS**. There are many tutorials, but I prefer the **official documentation**:

🔗 [Raspberry Pi OS Installation](https://www.raspberrypi.com/software/)

When you write the image, set your own username and password and enable SSH.

Next, **find the Raspberry Pi’s IP address** to connect to it from the iPad or another computer. Run this on the Pi itself:

```bash
hostname -I
```

The first value is the local address, something like `192.168.1.100` (the one I use in the rest of the post). You can then connect via SSH with the user you created:

```bash
ssh <user>@192.168.1.100
```

After entering the password (set during installation), **welcome to your new server**! 🎉

---

## **1️⃣ Installing Conda on Raspberry Pi**
By default, **Python** comes pre-installed. Now, install **Conda** using:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

---

## **2️⃣ Installing and Starting MLflow**
Once Conda is installed, open a new SSH session so the shell finds it, create an environment and install **MLflow** there:

```bash
conda create -n mlops python=3.12 -y
conda activate mlops
pip install mlflow
```

Then start the server, reachable only from the Pi itself:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

From a second SSH session, check that it answers:

```bash
curl http://127.0.0.1:5000/health
```

It should print `OK`. To see the interface on another device, use the same SSH tunnel I explain for VS Code in section 7, with port 5000 instead of 8080.

---

## **3️⃣ Installing Docker**
To set up **Docker**, use:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y docker.io
```

---

## **4️⃣ Installing Tmux and Neovim**
To improve terminal workflow and coding experience, install **Tmux** and **Neovim**:

```bash
sudo apt update && sudo apt install -y tmux
```

For **Neovim**:

```bash
sudo apt update
sudo apt install -y neovim python3-neovim python3-venv nodejs npm git curl build-essential
```

The configuration below needs a recent Neovim, so use a Raspberry Pi OS based on Debian Trixie (it ships Neovim 0.10). Node.js is for `coc.nvim` and `python3-venv` is for Black.

The plugins are managed with [vim-plug](https://github.com/junegunn/vim-plug), which is installed separately:

```bash
sh -c 'curl -fLo "${XDG_DATA_HOME:-$HOME/.local/share}"/nvim/site/autoload/plug.vim --create-dirs \
  https://raw.githubusercontent.com/junegunn/vim-plug/master/plug.vim'
```

### **🔹 Neovim Configuration for Python Development**
To configure **Neovim** for a better coding experience:

```bash
mkdir -p ~/.config/nvim
nano ~/.config/nvim/init.vim
```

Paste the following **Neovim config** for **line numbers, syntax highlighting, and autocompletion**:

```vim
" --- General Settings ---
set number            " Show line numbers
set mouse=a           " Enable mouse support
set cursorline        " Highlight the current line
set expandtab         " Use spaces instead of tabs
set shiftwidth=4      " Indentation size
set tabstop=4         " Tab size
set autoindent        " Maintain indentation
set smartindent       " Smart indentation
set background=dark   " Dark theme
set termguicolors     " Enable true colors
set encoding=utf-8    " UTF-8 support
syntax on             " Enable syntax highlighting
filetype plugin indent on " Enable plugins and indentation

" --- Plugins ---
call plug#begin('~/.vim/plugged')

" File explorer
Plug 'preservim/nerdtree'

" Fuzzy file search
Plug 'junegunn/fzf', { 'do': { -> fzf#install() } }
Plug 'junegunn/fzf.vim'

" Autocompletion and language servers
Plug 'neoclide/coc.nvim', {'branch': 'release'}

" Improved syntax highlighting (the master branch works with Neovim 0.10)
Plug 'nvim-treesitter/nvim-treesitter', {'branch': 'master', 'do': ':TSUpdate'}

" Python formatter
Plug 'psf/black', {'branch': 'stable'}

" Status bar
Plug 'vim-airline/vim-airline'

call plug#end()

" --- Keybindings ---
" Open/close file explorer
nnoremap <C-n> :NERDTreeToggle<CR>
" Quick file search
nnoremap <C-p> :Files<CR>

" --- coc.nvim Configuration ---
let g:coc_global_extensions = ['coc-pyright', 'coc-json', 'coc-html', 'coc-tsserver']

" Auto-format Python code on save
autocmd BufWritePre *.py :Black
```

Open `nvim`, run `:PlugInstall` and restart it. The first time you open a file, `coc.nvim` installs its extensions; the first time you save a Python file, Black creates its own environment, so that save takes longer.

---

## **5️⃣ Installing and Configuring VS Code (`code-server`)**
### **🚀 Installing `code-server`**
```bash
curl -fsSL https://code-server.dev/install.sh | sh
```

### **🚀 Enabling `code-server`**
```bash
sudo systemctl enable --now code-server@$USER
```

If the service is masked:
```bash
sudo systemctl unmask code-server@$USER
sudo systemctl restart code-server@$USER
```

### **🚀 Checking `code-server` status**
```bash
sudo systemctl status code-server@$USER
```

If **active (running)** appears, `code-server` is working.

---

## **6️⃣ Configuring `code-server` for iPad Access**
`code-server` includes a terminal, so whoever opens it can run commands on your Pi with your user. That is why the [official guide](https://coder.com/docs/code-server/guide) says never to expose it to the internet without authentication and encryption. The configuration below keeps it listening only on the Pi itself, with a password, and you reach it through an **SSH tunnel**, which encrypts the traffic.

Edit the config file:

```bash
nano ~/.config/code-server/config.yaml
```

Set the following configuration:

```yaml
bind-addr: 127.0.0.1:8080              # Only the Pi itself can connect
auth: password                         # Ask for a password
password: <a-long-password-of-your-own> # Or keep the one code-server generated
cert: false                            # The SSH tunnel encrypts the traffic
```

Save (`Ctrl + X`, `Y`, `Enter`), then restart:

```bash
sudo systemctl restart code-server@$USER
```

Check that it listens on the right address:

```bash
sudo ss -tlnp | grep 8080
```

The local address must be `127.0.0.1:8080`. If you see `0.0.0.0:8080` or `*:8080`, the whole network can reach it: review the config file and restart.

---

## **7️⃣ Accessing VS Code from the iPad**
First open the tunnel **from the device you want to work on**. On the iPad you need an SSH app that supports port forwarding, such as [Blink Shell](https://docs.blink.sh/advanced/advanced-ssh); on a computer, the normal terminal is enough:

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@192.168.1.100
```

The command prints nothing and stays open: while it runs, port 8080 on your device leads to port 8080 on the Pi. Then open **Safari or Chrome** on the same device and enter:

```
http://localhost:8080
```

✅ If everything is correct, `code-server` asks for the password and **VS Code opens in the browser**.

iPadOS can suspend apps in the background, and that closes the tunnel. Keeping the SSH app next to the browser in Split View avoids it.

For MLflow, the tunnel is the same with its port, and the address is `http://localhost:5000`:

```bash
ssh -N -L 5000:127.0.0.1:5000 <user>@192.168.1.100
```

---

## **8️⃣ Troubleshooting**
### **🔹 If `code-server` doesn’t load**
1. Check if `code-server` is running:
    ```bash
    sudo systemctl status code-server@$USER
    ```
2. Try accessing from Raspberry Pi itself:
    ```bash
    curl -v http://127.0.0.1:8080
    ```
    It should answer with a redirect to the login page.
3. Check that the SSH tunnel is still open on the iPad.
4. Ensure Raspberry Pi and iPad are on the **same network**.

### **🔹 If the port is occupied (`EADDRINUSE`)**
1. Kill previous processes:
    ```bash
    pkill -f code-server
    ```
2. Restart `code-server`:
    ```bash
    sudo systemctl restart code-server@$USER
    ```
3. Verify the port:
    ```bash
    sudo ss -tlnp | grep 8080
    ```


---

With this setup, your **Raspberry Pi 5** becomes a **powerful MLOps workstation**. 🚀🔥  
If you have questions, write to me on [LinkedIn](https://www.linkedin.com/in/djimenezm) or [GitHub](https://github.com/carlosjimenez88M).
