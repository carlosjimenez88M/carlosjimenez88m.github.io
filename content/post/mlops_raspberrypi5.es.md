---
title: "Una Raspberry Pi 5 detrás del iPad: VS Code, MLflow y Docker"
date: 2025-02-23
lastmod: 2027-01-01
draft: false
description: "Cómo preparar una Raspberry Pi 5 con MLflow, Docker y VS Code, y abrirla desde un iPad por un túnel SSH. Pasos revisados en diciembre de 2026."
categories: ["Edge Computing", "MLOps"]
tags: ["raspberry-pi", "mlflow", "edge-ai", "docker", "vscode"]
images: ["/img/social/mlops-raspberry-pi.png"]
socialImageAlt: "Una Raspberry Pi 5 detrás del iPad: VS Code, MLflow y Docker"
readerGuide:
  summary: "Una instalación de febrero de 2025, con los comandos revisados en diciembre de 2026 para el Raspberry Pi OS basado en Debian Trixie."
  scope: "Hice la instalación en febrero de 2025. Los comandos se revisaron en diciembre de 2026 para el Raspberry Pi OS basado en Debian Trixie, y este post no tiene registro de una corrida completa en una Pi desde entonces. Supone una red de casa, sin abrir nada a internet."
---

Hoy pasé varias horas intentando instalar Visual Studio Code en la Raspberry Pi, para complementar mi iPad Pro como herramienta de desarrollo. La Pi es una de las herramientas que más uso para practicar MLOps, tanto para diseñar pipelines como para las API de inferencia.

Aquí están los pasos en orden, desde el sistema operativo. Al final, VS Code corre en la Pi y se abre en el navegador del iPad.

## Para qué quiero una Pi detrás del iPad

La uso como servidor para probar deployments de edge computing. También hago ahí mis prototipos, porque puedo probar los archivos que deja cada paso de un pipeline y cómo un modelo reemplaza a otro. Y cuando busco los hiperparámetros de un modelo, me ayuda a probarlos con grid search o con métodos bayesianos.

Me gusta mucho usar Weights & Biases (W&B) para ver cuántos recursos gasta cada servicio que creo, y eso me ayuda a mejorar como programador. MLflow, corriendo en la misma Pi, lleva el registro de los modelos y sus actualizaciones. Y con Docker compruebo que el código corre en un entorno limpio antes de hacer el commit.

## Un usuario, SSH y la dirección de la Pi

Primero instala Raspberry Pi OS de 64 bits, el que está basado en Debian Trixie, porque de él dependen el instalador de Conda y la configuración de Neovim que vienen más abajo. Hay muchos tutoriales, pero yo prefiero la [documentación oficial](https://www.raspberrypi.com/software/). Cuando grabes la imagen, define tu propio usuario y contraseña, y habilita SSH.

Para conectarte desde el iPad o desde otra computadora necesitas la dirección IP de la Pi. Ejecuta esto en la propia Pi:

```bash
hostname -I
```

Si aparecen varias, elige la dirección de la red que la Pi comparte con tu iPad, algo como `192.168.1.100`, que es la que uso en el resto del post. Ya puedes conectarte por SSH con el usuario que creaste:

```bash
ssh <user>@192.168.1.100
```

Escribe la contraseña que definiste en la instalación y ¡te doy la bienvenida a tu nuevo servidor!

## Conda, para darle a MLflow su propio entorno

Python ya viene instalado. Con Conda puedes crear entornos separados, y así lo que instales para un proyecto no se mezcla con el resto del sistema:

```bash
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh
```

Cuando el instalador te pregunte si quieres inicializar Conda en tu shell, responde que sí; si no, `conda activate` no va a funcionar en el siguiente paso.

## MLflow: inícialo y comprueba que responde

Abre una nueva sesión SSH para que el shell encuentre Conda, crea un entorno e instala MLflow ahí:

```bash
conda create -n mlops python=3.12 -y
conda activate mlops
pip install mlflow
```

Inicia el servidor. Con esta dirección solo se puede llegar a él desde la propia Pi:

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Desde una segunda sesión SSH, comprueba que responde:

```bash
curl http://127.0.0.1:5000/health
```

Debería imprimir `OK`. Para ver la interfaz en el iPad vas a usar un túnel SSH, el mismo que explico más abajo para VS Code, con el puerto 5000 en lugar del 8080.

## Docker, desde los paquetes del sistema

Actualiza el sistema e instálalo:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y docker.io
```

## Tmux y Neovim, para cuando trabajes en la terminal

Tmux mantiene vivas las sesiones de la terminal aunque se corte la conexión:

```bash
sudo apt update && sudo apt install -y tmux
```

Para dejar MLflow corriendo, detenlo e inícialo otra vez dentro de una sesión de tmux, con su entorno activado, porque el que ya tienes abierto depende de su sesión SSH.

Neovim viene con más paquetes. Node.js es para `coc.nvim`, el plugin de autocompletado, y `python3-venv` es para Black, que le da formato al código:

```bash
sudo apt update
sudo apt install -y neovim python3-neovim python3-venv nodejs npm git curl build-essential
```

La configuración de abajo necesita un Neovim reciente, y Trixie trae el 0.10. Su Node.js, el 20.19, sí se queda corto: `coc.nvim` pide la versión 22.15.0 o una posterior, así que antes de abrir Neovim instala una versión LTS actual para ARM64 desde el sitio oficial de Node.js y compruébala con `node --version`.

Los plugins se manejan con [vim-plug](https://github.com/junegunn/vim-plug), que se instala aparte:

```bash
sh -c 'curl -fLo "${XDG_DATA_HOME:-$HOME/.local/share}"/nvim/site/autoload/plug.vim --create-dirs \
  https://raw.githubusercontent.com/junegunn/vim-plug/master/plug.vim'
```

### Una configuración de Neovim para Python

Crea el archivo de configuración:

```bash
mkdir -p ~/.config/nvim
nano ~/.config/nvim/init.vim
```

Pega esto. Trae números de línea, resaltado de sintaxis, autocompletado y un buscador de archivos, y aplica Black cada vez que guardas un archivo de Python:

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

Abre `nvim`, ejecuta `:PlugInstall` y reinícialo. Ten paciencia la primera vez: al abrir un archivo, `coc.nvim` instala sus extensiones, y al guardar uno de Python, Black crea su propio entorno, así que ese guardado tarda más.

## VS Code corre en la Pi con `code-server`

`code-server` es VS Code como servidor: corre en la Pi y tú lo usas desde un navegador. Instálalo:

```bash
curl -fsSL https://code-server.dev/install.sh | sh
```

Habilítalo. Arranca ahora mismo y también cada vez que enciendas la Pi:

```bash
sudo systemctl enable --now code-server@$USER
```

Si te dice que el servicio está enmascarado (*masked*), desenmascáralo y reinícialo:

```bash
sudo systemctl unmask code-server@$USER
sudo systemctl restart code-server@$USER
```

Después repite el `enable --now` de arriba, porque desenmascarar el servicio no hace que arranque al encender la Pi.

Comprueba su estado:

```bash
sudo systemctl status code-server@$USER
```

Si aparece `active (running)`, `code-server` está funcionando.

## Antes de abrirlo en el iPad, haz que solo escuche en la Pi

`code-server` incluye una terminal, así que quien lo abra puede ejecutar comandos en tu Pi con tu usuario. Por eso la [guía oficial](https://coder.com/docs/code-server/guide) dice que nunca lo expongas a internet sin autenticación y cifrado. Con la configuración de abajo escucha solo en la propia Pi y pide contraseña, y tú llegas a él por un **túnel SSH**, que cifra el tráfico.

Edita el archivo de configuración:

```bash
nano ~/.config/code-server/config.yaml
```

Déjalo así, con una contraseña tuya:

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

## El iPad entra por un túnel SSH

El túnel se abre desde el dispositivo en el que quieres trabajar. En el iPad necesitas una app de SSH que admita reenvío de puertos, como [Blink Shell](https://docs.blink.sh/advanced/advanced-ssh); en una computadora basta con la terminal normal:

```bash
ssh -N -L 8080:127.0.0.1:8080 <user>@192.168.1.100
```

El comando no imprime nada y se queda abierto. Mientras corre, el puerto 8080 de tu dispositivo lleva al puerto 8080 de la Pi. Ahora abre Safari o Chrome en el mismo dispositivo y escribe:

```
http://localhost:8080
```

Si todo está bien, `code-server` te pide la contraseña y VS Code se abre en el navegador.

iPadOS puede suspender las apps en segundo plano, y eso cierra el túnel. Se evita si mantienes la app de SSH junto al navegador en Split View.

Para MLflow abre otro túnel igual, con su puerto, y entra a `http://localhost:5000`:

```bash
ssh -N -L 5000:127.0.0.1:5000 <user>@192.168.1.100
```

## Si algo no carga

### `code-server` no responde

1. Comprueba si está corriendo:
    ```bash
    sudo systemctl status code-server@$USER
    ```
2. Intenta acceder desde la propia Raspberry Pi:
    ```bash
    curl -v http://127.0.0.1:8080
    ```
    Debería responder con una redirección a la página de inicio de sesión.
3. Comprueba que el túnel SSH siga abierto en el iPad.
4. Asegúrate de que la Raspberry Pi y el iPad estén en la misma red.

### El puerto está ocupado (`EADDRINUSE`)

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

## La primera versión se abría sin contraseña

El cambio que más importa desde febrero de 2025 está en el archivo de configuración. Entonces este post dejaba a `code-server` escuchando en `0.0.0.0` con `auth: none`, y con eso VS Code se abría en el iPad. Se habría abierto igual en cualquier otro dispositivo de la red, con una terminal que ejecuta comandos con tu usuario. Si seguiste aquella versión, cambia esas dos líneas. Una vez abierto, el editor se ve igual de las dos maneras, y nada en la pantalla te va a avisar.

Después de tanto instalar, una de mis formas favoritas de programar es en la Pi con Tmux y Neovim, dentro de una sesión SSH, sin ningún puerto abierto para el editor.

Queda algo pendiente. Los comandos se revisaron en diciembre de 2026, y este post no tiene registro de una corrida completa en una Pi desde entonces. Si haces una y se detiene en algún paso, cuéntame en cuál por [LinkedIn](https://www.linkedin.com/in/djimenezm) o [GitHub](https://github.com/carlosjimenez88M).
