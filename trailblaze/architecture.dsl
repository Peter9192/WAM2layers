/*
 * WAM2layers after the refactor of round 5, as a C4 model for Structurizr.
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

        workflows -> config "Reads"
        workflows -> datasets "raw_data(dataset, location, settings)"
        workflows -> store "Composes the forcing data"
        workflows -> simulation "Gives it the forcing data"
        workflows -> output "Writes what run() gives back"
        datasets -> era5Files "fetch"
        datasets -> arco "fetch"
        datasets -> esgf "fetch"
        store -> integrate "integrated()"
        store -> forcingStore "save() writes whole days; open_store() reads"
        store -> opendap "open_store() streams or copies"
        store -> conventions "Two-layer format, checks"
        simulation -> interpolation "forcing(start, end)"
        simulation -> model "step(state, forcing, ...)"
        simulation -> tagging "Tagging mask"
        interpolation -> model "Grid, Forcing"
        output -> outputStore "Writes"
        output -> conventions "Attributes"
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
