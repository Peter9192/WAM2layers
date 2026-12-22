/*
 * WAM2layers after the refactor of round 6 (three kinds of data), as a C4 model for Structurizr.
 * Paste into https://structurizr.com/dsl (or run structurizr-lite) to see the views.
 * The call graphs in docs/how_it_works.md show the same structure from the code; this
 * file is written by hand, for discussing the design.
 */
workspace "WAM2layers" "Atmospheric moisture tracking, after the round 5 refactor" {

    model {
        researcher = person "Researcher" "Tracks where rain came from, or where evaporation goes."

        era5Files = softwareSystem "ERA5 files" "netCDF from the Climate Data Store, on a disk." "External"
        arco = softwareSystem "ARCO-ERA5" "ERA5 as one Zarr store in Google Cloud." "External"
        esgf = softwareSystem "ESGF" "CMIP6 and CMIP7 model output (CMIP6, UKESM)." "External"
        opendap = softwareSystem "4TU OPeNDAP" "Shared forcing stores, such as 83 years of ERA5 at 0.5 degrees." "External"

        wam = softwareSystem "WAM2layers" "Moisture tracking with layers." {
            cli = container "Command line" "wam2layers preprocess / track / visualize" "Python, click"
            docs = container "Documentation" "Explanations that run as code, call graphs, and a form that writes config files." "Sphinx, myst-nb"
            controlCentre = container "Control centre" "A live simulation in the browser: play, step back, the input fields." "Python server, MapLibre (experimental)"
            forcingStore = container "Forcing store" "One netCDF file per day; says in its attributes which settings made it." "Folder or URL" "Store"
            outputStore = container "Output" "Tracked moisture per output time, with the whole config." "netCDF files" "Store"

            package = container "wam2layers package" "Python API: the CLI, the docs and the control centre use the same functions." "Python, numpy, xarray" {
                config = component "config" "All settings in sections: raw_data, forcing_data, the run. Its JSON schema feeds the form."
                workflows = component "workflows" "preprocess and track: compositions of a few functions."
                datasets = component "datasets" "fetch and fix for each dataset: era5, arco_era5, cmip6, ukesm."
                integrate = component "forcing.integrate" "Integrates the levels into layers (any number), with the moisture fluxes."
                store = component "forcing.store" "Forcing data as a function of time: integrated, open_store, save, crop."
                interpolation = component "forcing.interpolation" "Interpolates the forcing data to any time; fluxes at the sides of the cells."
                simulation = component "simulation" "The time loop: substeps, tagging; gets forcing data, gives output."
                model = component "model" "The numerics, numpy only (JAX works too): grid, state, step, vertical flux, solvers."
                tagging = component "tagging" "The tagging region, from a box, a shapefile or a mask."
                output = component "output" "Writes the output, and reads it back to restart."
                conventions = component "conventions" "Names and attributes, the two-layer file format, checks."
            }
        }

        researcher -> cli "Runs"
        researcher -> docs "Reads, writes a config with the form"
        researcher -> controlCentre "Explores a simulation"
        cli -> package "Calls workflows"
        controlCentre -> package "Steps a Simulation"
        docs -> package "Runs examples, draws call graphs, reads the config schema"

        track -> forcing "Asks for the forcing during each step"
        track -> model "step(state, forcing, ...)"
        track -> output "Gives the output of a run"
        forcing -> atmosphere "from_atmosphere: atmosphere.at(t), then to_layers"
        forcing -> model "Grid, StepForcing"
        forcing -> stores "Days in a folder or on a server"
        output -> stores "Files in a folder or on a server"
        atmosphere -> stores "download (4TU)"
        atmosphere -> era5Files "fetch"
        atmosphere -> arco "fetch"
        atmosphere -> esgf "fetch"
        stores -> forcingStore "Reads and writes whole days"
        stores -> outputStore "Reads and writes output times"
        stores -> opendap "Reads over OPeNDAP"
        forcing -> conventions "Two-layer format, checks"
        output -> conventions "Attributes"
        forcing -> config "Reads"
        track -> config "Reads"
    }

    views {
        systemContext wam "Context" {
            include *
            autoLayout lr
        }
        container wam "Containers" {
            include *
            autoLayout lr
        }
        component package "Components" {
            include *
            autoLayout lr
        }
        styles {
            element "External" {
                background #999999
                color #ffffff
            }
            element "Store" {
                shape cylinder
            }
            element "Person" {
                shape person
            }
        }
    }
}
