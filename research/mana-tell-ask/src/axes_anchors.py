"""Tres ejes semánticos (SemAxis) fijados antes de proyectar nada. Mitad de las anclas construye el eje; la otra mitad lo valida."""
EJES = {
 'ausencia': dict(pos=["te fuiste y me dejaste", "ya no estás aquí", "se marchó y nunca volvió", "te perdí para siempre", "me quedé solo esperándote", "la casa está vacía sin ella", "nos dijimos adiós", "extraño tu voz por las noches",
                       "hace años que no la veo", "tu lado de la cama está frío", "se acabó lo nuestro", "nadie regresa a esta puerta"],
                  neg=["estás aquí conmigo", "por fin nos encontramos", "ella volvió a casa", "te abrazo toda la noche", "llegaste a mi vida", "despertamos juntos", "nunca nos vamos a separar", "te tengo entre mis brazos",
                       "la vi hoy y nos besamos", "tu cuerpo está junto al mío", "empieza lo nuestro", "todos regresaron a cenar"]),
 'derrota': dict(pos=["ya no hay salida", "todo está perdido", "me rindo, no puedo más", "nada tiene remedio", "se acabó la esperanza", "estoy hundido y sin fuerzas", "el mundo se cae a pedazos", "no queda nada por hacer",
                      "nos ganó la tristeza", "me muero poco a poco", "todo fue inútil", "el dolor no termina"],
                 neg=["vamos a salir adelante", "mañana saldrá el sol", "todavía podemos lograrlo", "todo tiene solución", "nunca pierdas la esperanza", "me levanto con más fuerza", "el mundo puede cambiar", "queda mucho por vivir",
                      "nos ganó la alegría", "vuelvo a nacer cada día", "valió la pena luchar", "el dolor ya se cura"]),
 'colectivo': dict(pos=["la gente del pueblo salió a la calle", "la guerra mata a los niños", "los pobres no tienen pan", "el gobierno le miente al país", "talaron el bosque entero", "los migrantes cruzan la frontera", "la policía golpeó a los estudiantes", "hay hambre en el mundo",
                        "los ricos compran la tierra", "la ciudad está llena de humo", "mataron a un líder del pueblo", "la sociedad los rechaza"],
                   neg=["tu piel y mi piel en la cama", "tu beso me quita el sueño", "los novios se miran a los ojos", "mi corazón te quiere solo a ti", "acaricio tu cintura", "los amantes duermen abrazados", "tu boca besó mi cuello", "hay amor en tu mirada",
                        "ella compra flores para su novio", "la habitación huele a tu perfume", "besaron sus labios en secreto", "su novia lo abraza"])}
