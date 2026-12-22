# Distribución: «More Dimensions, Same Blind Spot» (QOTSA)

Borradores listos para adaptar. Nada de esto se ha publicado. Enlace del ensayo:
https://carlosdanieljimenez.com/post/2026-11-03-qotsa-from-loop-to-arc/

## Hacker News

Enviar como enlace normal, no como «Show HN» (esa categoría es para cosas que la gente puede probar). Usar el título original del ensayo, sin adornos:

> More Dimensions, Same Blind Spot: What Embeddings Miss in 25 Years of Queens of the Stone Age

Primer comentario opcional, del autor, breve y con los límites a la vista:

> Author here. I set out to test a listening impression (QOTSA songs move from looping to arguing) and ended up testing the tools. Every embedding I tried, including text-embedding-3-large at 256 to 3,072 dimensions, detects the refrain disappearing. None detects the relation between passages: who does what to whom, under what condition. It's a small, exploratory corpus (88 lyrics, two LLM readers, no human annotation yet), and the limits table is in the post. Total provider cost was USD 3.61. Happy to answer questions about the method.

Mejor momento: entre semana, mañana en EE. UU. (8–10 a. m., hora del Este). Un solo intento; no reenviar.

## LinkedIn, inglés

> Embeddings are good at telling you what a text is about. They are bad at telling you who did what to whom.
>
> I tested this on 25 years of Queens of the Stone Age lyrics: 88 songs, six text representations, OpenAI embeddings at four sizes.
>
> Every one of them detected the refrain disappearing over the band's career. None of them detected the direction a song takes. 256 dimensions saw exactly what 3,072 saw.
>
> If you build RAG or agent memory, the practical version: when a claim depends on the relation between two passages, test whether your retriever actually delivers both. In this study, catalog-wide retrieval completed 0 of 6 such tasks.
>
> Exploratory, small corpus, limits in the post: [enlace]

## LinkedIn, español

> Los embeddings saben de qué trata un texto. No saben quién le hizo qué a quién.
>
> Lo probé con 25 años de letras de Queens of the Stone Age: 88 canciones, seis representaciones de texto y los embeddings de OpenAI en cuatro tamaños.
>
> Todas detectan que el estribillo desaparece a lo largo de la carrera de la banda. Ninguna detecta la dirección que toma una canción. Con 256 dimensiones se ve lo mismo que con 3.072.
>
> Si construyes RAG o memoria para agentes, la versión práctica: cuando una afirmación depende de la relación entre dos pasajes, comprueba que tu retriever entregue ambos. En este estudio, la búsqueda sobre todo el catálogo completó 0 de 6 de esas tareas.
>
> Estudio exploratorio, corpus pequeño, límites en el ensayo: [enlace]

## Segunda publicación (una semana después)

Enlazar la nota «Four Tests Before You Trust a Retriever» con el caso del modelo que citó pasajes que nunca recibió (8 de 16 respuestas).

## Otros canales

- r/LanguageTechnology: título original y el primer comentario de HN adaptado.
- Comunidades en español (PyData, Python Colombia y México): esperar a que exista la versión en `/es/` (semana 2).
