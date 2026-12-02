import Mathlib
import SpatialIntel.DeltaRule
import SpatialIntel.Warmup
import SpatialIntel.StateBounds
import SpatialIntel.Chunk
import SpatialIntel.ChunkEquiv
import SpatialIntel.Loop
import SpatialIntel.DCA

/-!
# MainTheorem — агрегатор всех теорем + axiom audit.

Задача: после закрытия всех sorry ниже, выполнить `#print axioms` для главных теорем
и убедиться, что используются только propext / Classical.choice / Quot.sound.
-/

namespace SpatialIntel

-- Главная теорема формализации: chunked-реализация GDN-2 эквивалентна рекуррентной спецификации,
-- state ограничена при гипотезе сжатия, loop и DCA сохраняют свойства.
-- (Финальная формулировка — после того как кодеры закроют T2.MAIN и T1.3.)

end SpatialIntel
