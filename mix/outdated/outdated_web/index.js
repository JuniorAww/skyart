const { floor, tan, log, cos } = Math
const π = 3.1415926535
const n = 2 ** 11
const lon = -89.69405306572264
const lat = 35.063743310293034
const xtile = (lon + 180) / 360 * n
const ytile = (1 - log(tan(lat * π/180) + 1/cos(lat * π/180)) / π) / 2 * n
console.log(xtile, ytile)
