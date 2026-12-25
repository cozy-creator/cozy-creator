import { lazy, type ReactNode, Suspense } from "react"
import { createBrowserRouter, Navigate, type RouteObject } from "react-router-dom"
import { guardRedirects } from "./redirect"
import { Shell } from "./Shell"
import { ProjectRoute } from "./project"

const Account = lazy(() => import("../panels/Account").then((m) => ({ default: m.Account })))
const Datasets = lazy(() => import("../panels/library/Datasets").then((m) => ({ default: m.Datasets })))
const DatasetDrawer = lazy(() => import("../panels/library/Datasets").then((m) => ({ default: m.DatasetDrawer })))
const Files = lazy(() => import("../panels/Files").then((m) => ({ default: m.Files })))
const Models = lazy(() => import("../panels/library/Models").then((m) => ({ default: m.Models })))
const ModelDrawer = lazy(() => import("../panels/library/Models").then((m) => ({ default: m.ModelDrawer })))
const Packages = lazy(() => import("../panels/library/Packages").then((m) => ({ default: m.Packages })))
const PackageDrawer = lazy(() => import("../panels/library/Packages").then((m) => ({ default: m.PackageDrawer })))
const MachineDrawer = lazy(() => import("../panels/machines/MachineDrawer").then((m) => ({ default: m.MachineDrawer })))
const Machines = lazy(() => import("../panels/machines/Machines").then((m) => ({ default: m.Machines })))
const NewMachine = lazy(() => import("../panels/machines/Machines").then((m) => ({ default: m.NewMachine })))
const NewRun = lazy(() => import("../panels/newrun/NewRun").then((m) => ({ default: m.NewRun })))
const Projects = lazy(() => import("../panels/Projects").then((m) => ({ default: m.Projects })))
const ProjectSettings = lazy(() => import("../panels/ProjectSettings").then((m) => ({ default: m.ProjectSettings })))
const Settings = lazy(() => import("../panels/Settings").then((m) => ({ default: m.Settings })))
const RunDrawer = lazy(() => import("../panels/runs/RunDrawer").then((m) => ({ default: m.RunDrawer })))
const Runs = lazy(() => import("../panels/runs/Runs").then((m) => ({ default: m.Runs })))

/** Whatever threw, a person gets a line and a way back, and the file holds what was saved. */
function Broke() {
  return (
    <main className="gate">
      <h1>Something went wrong on this page</h1>
      <button type="button" className="tb" onClick={() => location.reload()}>
        Reload
      </button>
    </main>
  )
}

const drawer = (path: string, element: ReactNode, kind: "normal" | "wide" = "normal"): RouteObject => ({
  path,
  element: <Suspense fallback={null}>{element}</Suspense>,
  handle: { drawer: kind },
})

const drawers: RouteObject[] = [
  drawer("runs", <Runs />),
  drawer("runs/:number", <RunDrawer />),
  drawer("machines", <Machines />),
  drawer("machines/:name", <MachineDrawer />),
  drawer("machines/new", <NewMachine />),
  drawer("packages", <Packages />, "wide"),
  drawer("packages/:name", <PackageDrawer />, "wide"),
  drawer("models", <Models />, "wide"),
  drawer("models/:name", <ModelDrawer />, "wide"),
  drawer("datasets", <Datasets />, "wide"),
  drawer("datasets/:name", <DatasetDrawer />, "wide"),
  drawer("account", <Account />),
  drawer("projects", <Projects />),
  drawer("settings", <Settings />),
]

/** Made once, at its first use: a router reads where it is as it's made. */
let router: ReturnType<typeof createBrowserRouter> | null = null

export const theRouter = () =>
  (router ??= guardRedirects(createBrowserRouter([
    {
      path: "/",
      element: <ProjectRoute><Shell /></ProjectRoute>,
      errorElement: <Broke />,
      children: [
        // The empty canvas: `/` opens no project by itself (cl-980).
        { index: true, element: null },
        ...drawers,
        // A project's only address (cl-1171).
        {
          path: "p/:code",
          children: [
            { index: true, element: null },
            // A box opened: drawn over the canvas, by the canvas, which is always mounted (cl-1209).
            { path: "nodes/:card", element: null },
            ...drawers,
            drawer("new", <NewRun />),
            drawer("assets", <Files />),
            drawer("project-settings", <ProjectSettings />),
          ],
        },
        { path: "*", element: <Navigate replace to="/" /> },
      ],
    },
  ])))
