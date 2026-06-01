# Demo Examples

## HU1

### Objetivo

Mostrar que el asistente entiende la intencion de iniciar una contratacion y abre el flujo adecuado.

### Ejemplo

- Usuario: `Quiero contratar a alguien para el equipo de finanzas`
- Sistema: `Perfecto. Vamos a levantar tu solicitud de contratacion paso a paso.`
- Sistema: `Para empezar, dime el nombre completo del hiring manager.`

## HU2

### Objetivo

Mostrar que el asistente detecta informacion faltante y hace preguntas dinamicas para completar la solicitud.

### Ejemplo

- Usuario: `Es un puesto nuevo`
- Sistema: `Cuantas vacantes necesitas cubrir?`
- Usuario: `2`
- Sistema: `Cual es la ubicacion de trabajo de la posicion?`
- Usuario: `HABITAT-MEX`
- Sistema: `Cual es el centro de costos asociado a la posicion?`

## HU3

### Objetivo

Mostrar que el asistente valida reglas de negocio y devuelve mensajes claros cuando encuentra errores.

### Ejemplo 1

- Usuario: `No tengo aprobacion del HRBP`
- Sistema: `No puedo avanzar sin confirmar la aprobacion del HRBP y del second level manager.`

### Ejemplo 2

- Usuario: `Necesito 0 vacantes`
- Sistema: `El numero de vacantes debe ser un entero mayor a 0.`
