import type { SceneMoment, SceneShot } from "../../api/calcifer"
import { groundOf } from "./play"

/** The plan's own units: wide and high. */
const WIDE = 346
const HIGH = 510

/** The place from above, the front below: what stands there, who is where and where they look, and the camera. */
export function Plan({ shot, moment, colours }: { shot: SceneShot; moment?: SceneMoment; colours: Record<string, string> }) {
  const ground = groundOf(shot)
  const k = Math.min((WIDE - 20) / ground.width, (HIGH - 40) / ground.depth)
  const x = (at: number) => WIDE / 2 + (at - ground.left - ground.width / 2) * k
  const y = (at: number) => HIGH / 2 - (at - ground.bottom - ground.depth / 2) * k
  const camera = moment?.camera
  const angle = camera ? Math.atan2(camera[1][1] - camera[0][1], camera[1][0] - camera[0][0]) : 0
  const ray = (by: number) => `${x(camera![0][0] + Math.cos(angle + by) * 1.1)},${y(camera![0][1] + Math.sin(angle + by) * 1.1)}`
  return (
    <div className="scene-plan">
      <p><b>{shot.place}</b><span className="muted">from above</span></p>
      <svg viewBox={`0 0 ${WIDE} ${HIGH}`} role="img" aria-label={`${shot.place} from above`}>
        <rect className="scene-ground" data-room={shot.room ? true : undefined} x={x(ground.left)} y={y(ground.bottom + ground.depth)} width={ground.width * k} height={ground.depth * k} />
        {shot.things.filter(({ size }) => Math.max(...size) > 0.3).map(({ name, at, size }) => {
          const inside = size[0] * k > name.length * 7.5 && size[1] * k > 16
          return (
            <g key={name}>
              <rect className="scene-thing" x={x(at[0] - size[0] / 2)} y={y(at[1] + size[1] / 2)} width={size[0] * k} height={size[1] * k} />
              <text x={x(at[0])} y={inside ? y(at[1]) + 5 : y(at[1] - size[1] / 2) + 17}>{name}</text>
            </g>
          )
        })}
        {camera && <polygon className="scene-camera" points={`${x(camera[0][0])},${y(camera[0][1])} ${ray(0.5)} ${ray(-0.5)}`} />}
        {moment?.people.map(({ name, at, turn }) => {
          const [s, c] = [Math.sin((turn * Math.PI) / 180), Math.cos((turn * Math.PI) / 180)]
          const [px, py] = [x(at[0]), y(at[1])]
          // Turned by 0 they look to the front, which is below.
          const point = (far: number, aside: number) => `${px + s * far + c * aside},${py + c * far - s * aside}`
          return (
            <g key={name} style={{ fill: colours[name] }}>
              <circle cx={px} cy={py} r={11} />
              <polygon points={`${point(24, 0)} ${point(12, 7)} ${point(12, -7)}`} />
              <text className="scene-who" x={px} y={c > 0.3 ? py - 17 : py + 29}>{name}</text>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
