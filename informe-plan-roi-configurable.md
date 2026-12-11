# Informe y plan de acción — ROI de detección de plazas configurable

> Alcance revisado: `app/routers/parking.py`, `app/services/parking_vision.py`,
> `app/services/parking_manager.py`, `index.html`, `data/plazas_config.json` y tests.

## 1. Informe simple (resumen)

**Conclusión en una línea:** el **polígono ROI de cada plaza sí es configurable**
desde la UI y se guarda en disco, pero **los parámetros de detección dentro de
ese ROI no son configurables**: están fijos en el código. Por eso, aunque la
otra IA logró dibujar/mover las plazas, no se puede ajustar la sensibilidad de
detección (iluminación, sombras, cámara) sin editar código y reiniciar.

### Qué sí funciona hoy

| Capacidad | Evidencia |
|---|---|
| Definir plazas por cantidad/prefijo o nombres personalizados | `POST /api/parking/admin/plazas` — `app/routers/parking.py:354` |
| Marcar el ROI de una plaza con rectángulo arrastrando el mouse o con 4 clics de esquina | Panel “Calibración de Plazas” en `index.html` (modos `rect` y `points`, `index.html:238`); endpoints `POST /calibrar/roi` (`parking.py:421`) y `POST /calibrar/punto` (`parking.py:533`) |
| Conversión correcta de coordenadas de pantalla a píxeles de la imagen (`naturalWidth`/`naturalHeight`) | `index.html:1225` (`obtenerCoordenadasImagen`) |
| Borrar el ROI de una plaza para volver a marcarla | `DELETE /calibrar/roi/{plaza_id}` — `parking.py:449`; botón ✖ en `index.html:1191` |
| Persistir ROI + imagen base vacía en disco y recargarlos en caliente | `POST /calibrar/guardar` escribe `data/plano_vacio.jpg` y `{"plazas": {...}}` en `data/plazas_config.json` — `parking.py:594-599`; el worker los relee en `recargar_calibracion()` (`app/services/parking_vision.py:142`) |
| Detección por diferencia contra el plano vacío, recortada por el polígono ROI | `parking_vision.py:188-198` |
| Tests del flujo completo (admin → ROI rect + puntos → guardar → monitor detecta) | Pasan: `test_browser_calibration_and_monitor_frame_flow`, `test_multi_plaza_roi_admin_and_integrated_detection`, `test_admin_plazas_validation_and_custom_names` (verificados con pytest) |

### Qué NO es configurable hoy (la causa del problema)

1. **Umbral de ocupación fijo:** `umbral_ocupacion = 0.25` (25 % del ROI con
   cambios) como default del constructor `ParkingVisionWorker` —
   `parking_vision.py:131,133`, aplicado en `:198`. La instancia global se crea
   sin parámetros (`parking.py:75`) y **no existe endpoint, variable de entorno
   ni control en la UI para cambiarlo**.
2. **Umbral de diferencia de píxel fijo:** `cv2.threshold(diff, 35, ...)` —
   `parking_vision.py:190`. Es el parámetro que decide qué diferencia de brillo
   cuenta como “cambio”; con otra luz/sombra queda corto o se dispara solo.
3. **Desenfoque fijo:** `GaussianBlur(..., (21, 21))` en base y frame actual —
   `parking_vision.py:158,188`.
4. **Un solo umbral global:** no hay umbral por plaza ni por cámara, ni margen
   interior (*inset*) para excluir bordes, líneas de pintura o sombras del
   vecino. El polígono se aplica completo vía `fillPoly` (`parking_vision.py:195`).
5. **Sin diagnóstico para tunear:** `procesar_frame` calcula la proporción de
   cambios por plaza pero solo devuelve un booleano y la imagen anotada; el
   porcentaje no se expone en ningún endpoint ni header
   (`parking.py:250-257` solo manda totales/libres/asignadas/ocupadas). Sin ese
   número es imposible calibrar a ojo.

### Problemas secundarios del ROI en sí

6. **Estado del editor volátil:** `plazas_definidas` y los ROI en edición viven
   solo en el dict en memoria `calibracion_web` (`parking.py:78-87`). Al
   reiniciar el servidor, `GET /calibrar/estado` vuelve vacío aunque
   `plazas_config.json` exista: el manager y el worker sí cargan el archivo,
   pero el panel de administración no lo hidrata. Hay que redefinir la lista.
7. **Iniciar calibración borra los ROI previos en memoria:**
   `_iniciar_estado_calibracion(..., conservar_plazas=False)` por defecto
   (`parking.py:162-163`) se usa en los inicios desde cámara/imagen
   (`parking.py:492,510`); solo “usar plano guardado” conserva (`:473`).
   Volver a calibrar con cámara nueva hace perder en el editor lo ya marcado.
8. **Formato guardado pobre:** al guardar se escribe solo `{"plazas": {...}}`
   (`parking.py:597`): sin resolución base, fecha, cámara ni parámetros de
   detección. Las coordenadas son píxeles absolutos; si cambia la resolución
   de captura entre calibrar y monitorear, hoy se salva solo porque
   `procesar_frame` redimensiona el frame entrante al tamaño base
   (`parking_vision.py:185-186`).
9. **Validación del ROI débil:** `POST /calibrar/roi` solo exige 4 puntos de 2
   números (`parking.py:429-430`). No valida: dentro de la imagen, área mínima,
   puntos duplicados, polígono autointersecado (“moño”) ni orden de vértices
   (en modo 4 esquinas el orden lo pone el usuario con el clic). Tampoco hay
   “deshacer último punto”: ante un clic equivocado hay que borrar todo el ROI.
10. **Edición limitada:** no se pueden arrastrar vértices ya guardados; solo
    borrar el ROI completo y remarcar.
11. **Configuración actual de ejemplo:** `data/plazas_config.json` contiene una
    sola plaza (`P1`) enorme (casi todo el encuadre), útil como prueba pero no
    representativa de un estacionamiento real multi-plaza.

## 2. Plan de acción

Orden recomendado: primero lo que destraba el ajuste de sensibilidad (MVP), después robustez del editor. Cada fase es entregable por separado.

### Fase 0 — Definir el formato de configuración v2 (decisión previa)

- [ ] Extender `data/plazas_config.json` a un esquema v2, retrocompatible:

  ```json
  {
    "version": 2,
    "ancho_base": 1280,
    "alto_base": 720,
    "deteccion": {
      "umbral_ocupacion": 0.25,
      "umbral_diferencia_px": 35,
      "blur_kernel": 21
    },
    "plazas": {
      "P1": [[x, y], [x, y], [x, y], [x, y]]
    }
  }
  ```

- [ ] Mantener lectura del formato actual `{"plazas": {"P1": [[...]]}}`
      (sin `version`/`deteccion` → aplicar defaults actuales). Fuente única de
      verdad: el JSON (no variables de entorno), para poder cambiarlo desde la UI en caliente.

### Fase 1 (MVP) — Parámetros de detección configurables en backend

Archivos: `app/services/parking_vision.py`, `app/routers/parking.py`.

- [ ] Reemplazar los literales `0.25` (`:131`), `35` (`:190`) y `(21, 21)`
      (`:158,188`) por atributos del worker cargados desde `deteccion` en
      `recargar_calibracion()`.
- [ ] Nuevo modelo Pydantic `DeteccionConfig` con rangos validados:
      `umbral_ocupacion` 0.05–0.90, `umbral_diferencia_px` 5–100,
      `blur_kernel` impar 3–51.
- [ ] Nuevo endpoint `PUT /api/parking/calibrar/config-deteccion` (y lectura en
      el estado): valida con Pydantic (422 si está fuera de rango), escribe el
      JSON de forma atómica (archivo temporal + `os.replace`) preservando las
      plazas existentes, y recarga el worker sin reiniciar el servidor.
- [ ] `POST /calibrar/guardar` deja de pisar la sección `deteccion`: guarda
      `version`, `ancho_base`/`alto_base` del frame base y conserva los
      parámetros vigentes.

**Criterio de aceptación:** cambiar el umbral por API cambia el resultado de
`procesar_frame` sobre una imagen sintética límite, sobrevive a
`recargar_calibracion()` y a un reinicio del proceso.

### Fase 2 — Diagnóstico por plaza en el monitor (para poder tunear)

Archivos: `app/services/parking_vision.py`, `app/routers/parking.py`, `index.html`.

- [ ] Guardar el último cálculo por plaza (`ratio = cambios/area`, umbral
      aplicado, ocupada sí/no) en el worker y exponerlo en
      `GET /api/parking/monitor/diagnostico` (o dentro de `/estado`).
- [ ] Dibujar el porcentaje dentro de cada polígono en el frame anotado.
- [ ] En la UI: sliders de umbral de ocupación (%), umbral de diferencia (px) y
      desenfoque, con botón “Aplicar” que llama al `PUT` de la Fase 1, y barras
      por plaza con el ratio en vivo (amarillo cuando está cerca del umbral).

**Criterio de aceptación:** con una moto/persona cruzando, se ve el ratio subir
y se puede bajar/subir el umbral hasta que la plaza marque ocupado solo con un
vehículo estacionado, sin tocar código.

### Fase 3 — Persistir e hidratar el estado del editor ROI

Archivos: `app/routers/parking.py` (y `parking_manager.py` si se centraliza la carga).

- [ ] Al arrancar / en `GET /calibrar/estado`: si `plazas_definidas` está vacía,
      cargarla desde las claves de `plazas_config.json` (con su orden) y los ROI
      desde `plazas`.
- [ ] Que `calibrar/iniciar` e `iniciar_imagen` conserven los ROI ya guardados
      (pasar `conservar_plazas=True` o cargar el archivo antes de resetear
      puntos), igual que ya hace `usar_plano_guardado`.

**Criterio de aceptación:** reiniciar el servidor y abrir Calibración muestra
las mismas plazas y ROI que antes de reiniciar; volver a capturar plano no
borra lo marcado.

### Fase 4 — Validación y edición cómoda del ROI

Archivos: `app/routers/parking.py`, `index.html`.

- [ ] Helper `_validar_poligono(puntos, ancho, alto)`: 4 puntos dentro de la
      imagen, sin duplicados, área (shoelace) mínima configurable (ej. ≥ 400 px²),
      no autointersecado. Usarlo en `POST /calibrar/roi` y al completar el 4.º
      punto en `POST /calibrar/punto` (400 con mensaje claro, sin guardar).
- [ ] Endpoint `DELETE /calibrar/punto` (o `/calibrar/punto/ultimo`) para
      deshacer el último clic en modo 4 esquinas.
- [ ] (Opcional, si sobra tiempo) arrastrar vértices existentes con el mouse
      en el editor, reutilizando `POST /calibrar/roi`.

**Criterio de aceptación:** un ROI fuera de imagen, diminuto o en moño es
rechazado por API y por UI; un clic equivocado se deshace sin remarcar todo.

### Fase 5 (opcional, post-MVP) — Ajuste fino por plaza

- [ ] `inset_px` por plaza: encoger el polígono hacia su centroide (o erosionar
      la máscara) para excluir bordes/líneas/sombras al detectar.
- [ ] `umbral_ocupacion` opcional por plaza, con fallback al global de `deteccion`.
- [ ] Aviso si dos ROI se solapan más de un % definido.

### Fase 6 — Tests

Archivo: `tests/test_api.py` (o nuevo `tests/test_parking_config.py`).

- [ ] Lectura de config legada (formato actual) → defaults aplicados.
- [ ] `PUT config-deteccion` válido persiste y recarga; fuera de rango → 422.
- [ ] Mismo frame sintético con ratio intermedio: ocupado con umbral bajo, libre con umbral alto.
- [ ] ROI inválidos (fuera de imagen, área chica, autointersecado) → 400.
- [ ] Hidratación tras “reinicio” simulado: estado cargado desde archivo.
- [ ] Regresión: mantener verdes los 3 tests actuales de calibración/monitor.

## 3. Orden sugerido y esfuerzo relativo

| Fase | Prioridad | Esfuerzo | Desbloquea |
|---|---|---|---|
| 1. Parámetros configurables (backend) | Alta | Bajo–medio | Ya no hay que editar código para tunear sensibilidad |
| 2. Diagnóstico + sliders UI | Alta | Medio | Tunear viendo el % por plaza en vivo |
| 3. Hidratación/persistencia del editor | Media | Bajo | No perder plazas al reiniciar/recalibrar |
| 4. Validación + deshacer punto | Media | Medio | ROI siempre válidos; edición menos frustrante |
| 5. Inset/umbral por plaza | Baja | Medio | Falsos positivos por bordes/sombras en casos reales |
| 6. Tests | Transversal | Bajo–medio | Regresión segura en cada fase |
