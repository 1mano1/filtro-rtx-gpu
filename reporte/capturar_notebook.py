"""Capturas del notebook abierto en Jupyter (Chrome real vía Playwright) en PNG a doble resolución.
Uso: .venv\\Scripts\\python.exe reporte\\capturar_notebook.py [carpeta_del_notebook]"""
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

AQUI = Path(__file__).parent
CARPETA = Path(sys.argv[1]) if len(sys.argv) > 1 else AQUI.parent / 'notebook'
PUERTO, TOKEN = 8899, 'capturas'
# (nombre, índice de celda, desplazamiento en px desde el inicio de la celda)
TOMAS = [('01', 0, 0), ('02a', 3, 0), ('02b', 3, 640), ('03', 5, 0), ('04a', 6, 0), ('04b', 7, 330),
         ('05a', 8, 0), ('05b', 11, 280), ('06', 12, 0), ('07a', 14, 0), ('07b', 15, 620), ('08', 16, 0)]

IR = """([i, off]) => {
  const c = [...document.querySelectorAll('.jp-Notebook .jp-Cell')][i];
  c.scrollIntoView({block: 'start'});
  let p = c.parentElement;
  while (p && p.scrollHeight <= p.clientHeight + 5) p = p.parentElement;
  if (p) p.scrollTop += off - 8;
  document.activeElement.blur();
}"""

servidor = subprocess.Popen(['jupyter', 'notebook', '--no-browser', f'--port={PUERTO}',
                             f'--IdentityProvider.token={TOKEN}'], cwd=CARPETA,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    time.sleep(6)
    with sync_playwright() as p:
        nav = p.chromium.launch(channel='chrome')
        pag = nav.new_page(viewport={'width': 1400, 'height': 820}, device_scale_factor=2)
        pag.goto(f'http://127.0.0.1:{PUERTO}/notebooks/Filtro_RTX_GPU.ipynb?token={TOKEN}')
        pag.wait_for_selector('.jp-Notebook .jp-Cell')
        time.sleep(4)
        caja = pag.locator('.jp-Notebook .jp-Cell').first.bounding_box()
        x0, x1 = max(caja['x'] - 60, 0), min(caja['x'] + caja['width'] + 12, 1400)
        for nombre, i, off in TOMAS:
            pag.evaluate(IR, [i, off])
            time.sleep(1.2)
            pag.screenshot(path=str(AQUI / 'capturas' / f'pantalla_{nombre}.png'),
                           clip={'x': x0, 'y': 0, 'width': x1 - x0, 'height': 820})
            print('ok', nombre)
        nav.close()
finally:
    servidor.kill()
    subprocess.run(['taskkill', '/F', '/T', '/PID', str(servidor.pid)], capture_output=True)
