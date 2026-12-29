---
title: "MLOps en una Raspberry Pi 5: MLflow, Docker y VS Code desde un iPad"
date: 2025-02-23
draft: false
description: "Una guía para configurar una Raspberry Pi 5 como equipo de desarrollo de MLOps y usarla desde un iPad."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "docker", "vscode"]
---


Una de las herramientas que más uso para practicar **MLOps**, tanto para diseñar pipelines como API (para inferencia), es la **Raspberry Pi**. Hoy pasé varias horas intentando instalar **Visual Studio Code** para complementar mi **iPad Pro** como herramienta de desarrollo.

## **¿Por qué esta configuración?** 🤔

- Mejorar mis habilidades de programación: me gusta mucho usar **Weights & Biases (W&B)** para monitorear el uso de recursos de cada servicio que creo.
- Usar la **Raspberry Pi como servidor** me permite probar deployments de **edge computing**.
- Para el **desarrollo de prototipos escalables**, es una gran forma de probar artefactos y el **ciclo de vida de los modelos**.
- Cuando diseño un modelo a partir de sus **hiperparámetros**, me ayuda a afinar **grid search** o **métodos bayesianos** de forma eficiente para optimizar la experimentación.
- Correr **MLflow en edge computing** permite **optimizar** el model registry y las actualizaciones.
- **Usar Docker** ayuda a asegurar un **código limpio** antes de hacer commit de los cambios.

Hay muchas más razones, pero estas son las principales. Ahora bien, ¿cómo configuras la **Raspberry Pi** para aprovechar toda su potencia en MLOps?

---

## **🔧 Configurar la Raspberry Pi para MLOps**
Primero, instala **Raspberry Pi OS**. Hay muchos tutoriales, pero yo prefiero la **documentación oficial**:

🔗 [Instalación de Raspberry Pi OS](https://www.raspberrypi.com/software/)

Cuando grabes la imagen, define tu propio usuario y contraseña, y habilita SSH.

Después, **busca la dirección IP de la Raspberry Pi** para conectarte a ella desde el iPad u otra computadora. Ejecuta esto en la propia Pi:

```bash
hostname -I
```

El primer valor es la dirección local, algo como `192.168.1.100` (la que uso en el resto del post). Luego puedes conectarte por SSH con el usuario que creaste:

```bash
ssh <user>@192.168.1.100
```

Después de escribir la contraseña (la que definiste en la instalación), **¡te doy la bienvenida a tu nuevo servidor!** 🎉

---

## **1️⃣ Instalar Conda en la Raspberry Pi**
**Python** viene preinstalado por defecto. Ahora instala **Conda** con:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

---

## **2️⃣ Instalar e iniciar MLflow**
Una vez instalado Conda, abre una nueva sesión SSH para que el shell lo encuentre, crea un entorno e instala ahí **MLflow**:

```bash
conda create -n mlops python=3.12 -y
conda activate mlops
pip install mlflow
```

Después inicia el servidor, accesible solo desde la propia Pi:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Desde una segunda sesión SSH, comprueba que responde:

```bash
curl http://127.0.0.1:5000/health
```

Debería imprimir `OK`. Para ver la interfaz en otro dispositivo, usa el mismo túnel SSH que explico para VS Code en la sección 7, con el puerto 5000 en lugar del 8080.

---

## **3️⃣ Instalar Docker**
Para configurar **Docker**, usa:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y docker.io
```

---

## **4️⃣ Instalar Tmux y Neovim**
Para mejorar el flujo de trabajo en la terminal y la experiencia al programar, instala **Tmux** y **Neovim**:

```bash
sudo apt update && sudo apt install -y tmux
```

Para **Neovim**:

```bash
sudo apt update
sudo apt install -y neovim python3-neovim python3-venv nodejs npm git curl build-essential
```

La configuración de abajo necesita un Neovim reciente, así que usa un Raspberry Pi OS basado en Debian Trixie (trae Neovim 0.10). Node.js es para `coc.nvim` y `python3-venv` es para Black.

Los plugins se manejan con [vim-plug](https://github.com/junegunn/vim-plug), que se instala aparte:

```bash
sh -c 'curl -fLo "${XDG_DATA_HOME:-$HOME/.local/share}"/nvim/site/autoload/plug.vim --create-dirs \
  https://raw.githubusercontent.com/junegunn/vim-plug/master/plug.vim'
```

### **🔹 Configuración de Neovim para desarrollo en Python**
Para configurar **Neovim** y tener una mejor experiencia al programar:

```bash
mkdir -p ~/.config/nvim
nano ~/.config/nvim/init.vim
```

Pega la siguiente **configuración de Neovim** para tener **números de línea, resaltado de sintaxis y autocompletado**:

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

Abre `nvim`, ejecuta `:PlugInstall` y reinícialo. La primera vez que abras un archivo, `coc.nvim` instalará sus extensiones; la primera vez que guardes un archivo de Python, Black creará su propio entorno, así que ese guardado tardará más.

---

## **5️⃣ Instalar y configurar VS Code (`code-server`)**
### **🚀 Instalar `code-server`**
```bash
curl -fsSL https://code-server.dev/install.sh | sh
```

### **🚀 Habilitar `code-server`**
```bash
sudo systemctl enable --now code-server@$USER
```

Si el servicio está enmascarado (*masked*):
```bash
sudo systemctl unmask code-server@$USER
sudo systemctl restart code-server@$USER
```

### **🚀 Comprobar el estado de `code-server`**
```bash
sudo systemctl status code-server@$USER
```

Si aparece **active (running)**, `code-server` está funcionando.

---

## **6️⃣ Configurar `code-server` para acceder desde el iPad**
`code-server` incluye una terminal, así que quien lo abra puede ejecutar comandos en tu Pi con tu usuario. Por eso la [guía oficial](https://coder.com/docs/code-server/guide) dice que nunca lo expongas a internet sin autenticación y cifrado. La configuración de abajo hace que escuche solo en la propia Pi, con contraseña, y tú llegas a él por un **túnel SSH**, que cifra el tráfico.

Edita el archivo de configuración:

```bash
nano ~/.config/code-server/config.yaml
```

Pon la siguiente configuración:

```yaml
bind-addr: 127.0.0.1:8080              # Only the Pi itself can connect
auth: password                         # Ask for a password
password: <a-long-password-of-your-own> # Or keep the one code-server generated
cert: false                            # The SSH tunnel encrypts the traffic
```

Guarda (`Ctrl + X`, `Y`, `Enter`) y reinicia:

```bash
sudo systemctl restart code-server@$USER
```

Comprueba que escucha en la dirección correcta:

```bash
sudo ss -tlnp | grep 8080
```

La dirección local debe ser `127.0.0.1:8080`. Si ves `0.0.0.0:8080` o `*:8080`, toda la red puede llegar a él: revisa el archivo de configuración y reinicia.

---

## **7️⃣ Acceder a VS Code desde el iPad**
Primero abre el túnel **desde el dispositivo en el que quieres trabajar**. En el iPad necesitas una app de SSH que admita reenvío de puertos, como [Blink Shell](https://docs.blink.sh/advanced/advanced-ssh); en una computadora basta con la terminal normal:

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@192.168.1.100
```

El comando no imprime nada y se queda abierto: mientras corre, el puerto 8080 de tu dispositivo lleva al puerto 8080 de la Pi. Después abre **Safari o Chrome** en el mismo dispositivo y escribe:

```
http://localhost:8080
```

✅ Si todo está bien, `code-server` pide la contraseña y **VS Code se abre en el navegador**.

iPadOS puede suspender las apps en segundo plano, y eso cierra el túnel. Se evita si mantienes la app de SSH junto al navegador en Split View.

Para MLflow, el túnel es el mismo con su puerto, y la dirección es `http://localhost:5000`:

```bash
ssh -N -L 5000:127.0.0.1:5000 <user>@192.168.1.100
```

---

## **8️⃣ Solución de problemas**
### **🔹 Si `code-server` no carga**
1. Comprueba si `code-server` está corriendo:
    ```bash
    sudo systemctl status code-server@$USER
    ```
2. Intenta acceder desde la propia Raspberry Pi:
    ```bash
    curl -v http://127.0.0.1:8080
    ```
    Debería responder con una redirección a la página de inicio de sesión.
3. Comprueba que el túnel SSH siga abierto en el iPad.
4. Asegúrate de que la Raspberry Pi y el iPad estén en la **misma red**.

### **🔹 Si el puerto está ocupado (`EADDRINUSE`)**
1. Mata los procesos anteriores:
    ```bash
    pkill -f code-server
    ```
2. Reinicia `code-server`:
    ```bash
    sudo systemctl restart code-server@$USER
    ```
3. Verifica el puerto:
    ```bash
    sudo ss -tlnp | grep 8080
    ```


---

Con esta configuración, tu **Raspberry Pi 5** se convierte en una **potente estación de trabajo de MLOps**. 🚀🔥  
Si tienes preguntas, escríbeme por [LinkedIn](https://www.linkedin.com/in/djimenezm) o [GitHub](https://github.com/carlosjimenez88M).
