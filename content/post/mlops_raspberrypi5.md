---
title: "A Raspberry Pi 5 Behind the iPad: VS Code, MLflow, and Docker"
date: 2025-02-23
lastmod: 2027-01-01
draft: false
description: "How to set up a Raspberry Pi 5 with MLflow, Docker, and VS Code, and open it from an iPad through an SSH tunnel. Steps revised in December 2026."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "docker", "vscode"]
images: ["/img/social/mlops-raspberry-pi.png"]
socialImageAlt: "A Raspberry Pi 5 Behind the iPad: VS Code, MLflow, and Docker"
readerGuide:
  summary: "A setup from February 2025, with its commands revised in December 2026 for Raspberry Pi OS based on Debian Trixie."
  scope: "I did the installation in February 2025. The commands were revised in December 2026 for Raspberry Pi OS based on Debian Trixie, and this post has no record of a full run on a Pi since then. It assumes a home network, without opening anything to the internet."
---

Today I spent several hours trying to install Visual Studio Code on the Raspberry Pi, to complement my iPad Pro as a development tool. The Pi is one of the tools I use most for practicing MLOps, both for designing pipelines and for inference APIs.

Here are the steps in order, starting with the operating system. By the end, VS Code runs on the Pi and opens in the iPad's browser.

## Why I want a Pi behind the iPad

I use it as a server to test edge computing deployments. It's also where I build prototypes, because I can test the files each step of a pipeline leaves behind and how one model replaces another. And when I'm looking for a model's hyperparameters, it helps me try them out with grid search or Bayesian methods.

I'm a big fan of using Weights & Biases (W&B) to see how many resources each service I create is using, and that helps me become a better programmer. MLflow, running on the same Pi, keeps track of models and their updates. And with Docker I check that the code runs in a clean environment before I commit.

## A user, SSH, and the Pi's address

First, install the 64-bit Raspberry Pi OS based on Debian Trixie, because the Conda installer and the Neovim configuration below depend on it. There are many tutorials, but I prefer the [official documentation](https://www.raspberrypi.com/software/). When you write the image, set your own username and password and enable SSH.

To connect from the iPad or another computer, you need the Pi's IP address. Run this on the Pi itself:

```bash
hostname -I
```

If it prints several, choose the address on the network the Pi shares with your iPad, something like `192.168.1.100`, which is the one I use in the rest of the post. Now you can connect over SSH with the user you created:

```bash
ssh <user>@192.168.1.100
```

Enter the password you set during installation, and welcome to your new server!

## Conda, so MLflow gets its own environment

Python comes preinstalled. Conda lets you create separate environments, so what you install for one project doesn't get mixed up with the rest of the system:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

When the installer asks whether to initialize Conda in your shell, say yes, or `conda activate` won't work in the next step.

## MLflow: start it and check that it answers

Open a new SSH session so the shell can find Conda, create an environment, and install MLflow there:

```bash
conda create -n mlops python=3.12 -y
conda activate mlops
pip install mlflow
```

Start the server. With this address, it can only be reached from the Pi itself:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

From a second SSH session, check that it answers:

```bash
curl http://127.0.0.1:5000/health
```

It should print `OK`. To see the interface on the iPad you'll use an SSH tunnel, the same one I explain below for VS Code, with port 5000 instead of 8080.

## Docker, from the system packages

Update the system and install it:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y docker.io
```

## Tmux and Neovim, for when you work in the terminal

Tmux keeps your terminal sessions alive even if the connection drops:

```bash
sudo apt update && sudo apt install -y tmux
```

To leave MLflow running, stop it and start it again inside a tmux session, with its environment active, because the one you already started depends on its SSH session.

Neovim brings more packages with it. Node.js is for `coc.nvim`, the autocompletion plugin, and `python3-venv` is for Black, which formats the code:

```bash
sudo apt update
sudo apt install -y neovim python3-neovim python3-venv nodejs npm git curl build-essential
```

The configuration below needs a recent Neovim, and Trixie ships 0.10. Its Node.js, 20.19, does fall short: `coc.nvim` needs 22.15.0 or later, so before you open Neovim, install a current LTS version for ARM64 from the official Node.js site and check it with `node --version`.

The plugins are managed with [vim-plug](https://github.com/junegunn/vim-plug), which is installed separately:

```bash
sh -c 'curl -fLo "${XDG_DATA_HOME:-$HOME/.local/share}"/nvim/site/autoload/plug.vim --create-dirs \
  https://raw.githubusercontent.com/junegunn/vim-plug/master/plug.vim'
```

### A Neovim configuration for Python

Create the configuration file:

```bash
mkdir -p ~/.config/nvim
nano ~/.config/nvim/init.vim
```

Paste this in. It gives you line numbers, syntax highlighting, autocompletion, and a file finder, and it runs Black every time you save a Python file:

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

Open `nvim`, run `:PlugInstall`, and restart it. Be patient the first time: when you open a file, `coc.nvim` installs its extensions, and when you save a Python one, Black creates its own environment, so that save takes longer.

## VS Code runs on the Pi with `code-server`

`code-server` is VS Code as a server: it runs on the Pi, and you use it from a browser. Install it:

```bash
curl -fsSL https://code-server.dev/install.sh | sh
```

Enable it. It starts right away, and again every time you turn on the Pi:

```bash
sudo systemctl enable --now code-server@$USER
```

If it tells you the service is masked, unmask it and restart it:

```bash
sudo systemctl unmask code-server@$USER
sudo systemctl restart code-server@$USER
```

Then repeat the `enable --now` from above, because unmasking the service doesn't make it start when you turn on the Pi.

Check its status:

```bash
sudo systemctl status code-server@$USER
```

If you see `active (running)`, `code-server` is working.

## Before you open it on the iPad, make it listen only on the Pi

`code-server` includes a terminal, so whoever opens it can run commands on your Pi with your user. That's why the [official guide](https://coder.com/docs/code-server/guide) says never to expose it to the internet without authentication and encryption. With the configuration below, it listens only on the Pi itself and asks for a password, and you reach it through an **SSH tunnel**, which encrypts the traffic.

Edit the config file:

```bash
nano ~/.config/code-server/config.yaml
```

Leave it like this, with a password of your own:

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

Check that it's listening on the right address:

```bash
sudo ss -tlnp | grep 8080
```

The local address must be `127.0.0.1:8080`. If you see `0.0.0.0:8080` or `*:8080`, the whole network can reach it: review the config file and restart.

## The iPad comes in through an SSH tunnel

You open the tunnel from the device you want to work on. On the iPad you need an SSH app that supports port forwarding, such as [Blink Shell](https://docs.blink.sh/advanced/advanced-ssh); on a computer, the normal terminal is enough:

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@192.168.1.100
```

The command prints nothing and stays open. While it runs, port 8080 on your device leads to port 8080 on the Pi. Now open Safari or Chrome on the same device and enter:

```
http://localhost:8080
```

If everything is right, `code-server` asks for the password and VS Code opens in the browser.

iPadOS can suspend apps in the background, and that closes the tunnel. Keeping the SSH app next to the browser in Split View avoids it.

For MLflow, open another tunnel just like it with its own port, and go to `http://localhost:5000`:

```bash
ssh -N -L 5000:127.0.0.1:5000 <user>@192.168.1.100
```

## If something doesn't load

### `code-server` doesn't respond

1. Check whether it's running:
    ```bash
    sudo systemctl status code-server@$USER
    ```
2. Try to reach it from the Raspberry Pi itself:
    ```bash
    curl -v http://127.0.0.1:8080
    ```
    It should answer with a redirect to the login page.
3. Check that the SSH tunnel is still open on the iPad.
4. Make sure the Raspberry Pi and the iPad are on the same network.

### The port is taken (`EADDRINUSE`)

1. Kill the earlier processes:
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

## The first version opened without a password

The change that matters most since February 2025 is in the config file. Back then this post left `code-server` listening on `0.0.0.0` with `auth: none`, and with that VS Code opened on the iPad. It would have opened just as well on any other device on the network, with a terminal that runs commands as your user. If you followed that version, change those two lines. Once the editor is open it looks the same either way, so nothing on the screen will warn you.

After all that installing, one of my favorite ways to program is on the Pi with Tmux and Neovim, inside an SSH session, with no port open for the editor.

One thing is still pending. The commands were revised in December 2026, and this post has no record of a full run on a Pi since then. If you do one and it stops at some step, tell me which on [LinkedIn](https://www.linkedin.com/in/djimenezm) or [GitHub](https://github.com/carlosjimenez88M).
