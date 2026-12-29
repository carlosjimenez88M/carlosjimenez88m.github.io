"""Etiquetas de los conjuntos que no estaban en corpus.PRE. corpus.py está bajo candado, así que se amplía desde aquí."""
import corpus as C
BANDAS = {'Soda Stereo': 'sod', 'Caifanes': 'cai', 'Café Tacvba': 'caf', 'Héroes del Silencio': 'her', 'Enanitos Verdes': 'ena', 'Los Fabulosos Cadillacs': 'cad', 'Molotov': 'mol', 'Jaguares': 'jag',
          'La Ley': 'ley', 'Los Prisioneros': 'pri', 'Maldita Vecindad': 'mal', 'Fobia': 'fob', 'El Tri': 'tri', 'Hombres G': 'hom', 'Aterciopelados': 'ate', 'Jarabe de Palo': 'jar'}
POP = {'Luis Miguel': 'lmi', 'Alejandro Sanz': 'asa', 'Ricardo Arjona': 'arj', 'Juanes': 'jua', 'Shakira': 'sha', 'Chayanne': 'cha', 'Cristian Castro': 'cri', 'Reik': 'rei', 'Camila': 'cml', 'Sin Bandera': 'sba', 'La Oreja de Van Gogh': 'ore', 'Alejandro Fernández': 'afe', 'Juan Gabriel': 'jga', 'Marco Antonio Solís': 'mas', 'Franco de Vita': 'fdv', 'Ricardo Montaner': 'mon'}
C.PRE.update({'Sombrero verde': 'som', 'A tiempo de rock': 'ati', 'Maná': 'man', 'Noches de cantina': 'noc', 'Samaniego': 'sam', 'Bécquer': 'bec', **BANDAS, **POP})
C.YEAR.update(som=1981, ati=1983, man=1987, noc=2025)
