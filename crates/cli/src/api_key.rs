//! `cozy api-key`: the keys apps on this computer use OpenAI's Responses API at Calcifer with (`/v1/api-keys`, cl-1464).
use std::process::ExitCode;

use api::{
    calcifer::{ApiKey, ApiKeyList, CreatedApiKey, NewApiKey},
    config,
    error::Error,
};

use crate::{Context, calcifer_client::path, output, project};

#[derive(clap::Args, Debug)]
pub(crate) struct Args {
    #[command(subcommand)]
    verb: Verb,
}

#[derive(clap::Subcommand, Debug)]
enum Verb {
    /// Make a key for an app. It works only in the current project.
    New {
        /// What to call it, such as the app's name.
        name: String,
    },
    /// List your API keys. A key itself is shown only when it's made.
    #[command(alias = "list")]
    Ls,
    /// Revoke a key. The app that has it is refused from then on.
    Revoke {
        /// The key's name.
        name: String,
    },
}

pub(crate) async fn exec(ctx: &Context, args: Args) -> Result<ExitCode, Error> {
    match args.verb {
        Verb::New { name } => {
            let project = project::address(ctx).await?.id;
            let calcifer = ctx.calcifer().await?;
            let made: CreatedApiKey = calcifer
                .private_post("/v1/api-keys", &NewApiKey { name, project })
                .await?;
            if ctx.json {
                output::json(&made);
                return Ok(ExitCode::SUCCESS);
            }
            output::Record::new()
                .field("name", &made.api_key.name)
                .field("project", project_of(&made.api_key))
                .field("base url", &made.base_url)
                .field("api key", &made.key)
                .note("Paste the base URL and the key into the app. The key isn't shown again.")
                .print(ctx);
            // Another program had the usual port, so the next start may find another one free.
            let port = calcifer.holder().map(|holder| holder.address.port());
            if let (None, Some(port)) = (
                ctx.config.calcifer.port,
                port.filter(|port| *port != config::DEFAULT_CALCIFER_PORT),
            ) {
                output::warn(&format!(
                    "the base URL's port may change when Cozy restarts; cozy open --port {port} keeps it"
                ));
            }
        }
        Verb::Ls => {
            let held: ApiKeyList = ctx.calcifer().await?.get("/v1/api-keys").await?;
            if ctx.json {
                output::json(&held);
            } else if held.api_keys.is_empty() {
                output::nothing(ctx, "0 API keys");
                output::next(ctx, &["cozy api-key new <name>"]);
            } else {
                held.api_keys
                    .iter()
                    .fold(
                        output::Table::new(ctx, ["NAME", "PROJECT", "CREATED"]),
                        |table, key| {
                            table.row([key.name.as_str(), project_of(key), &day(key.created_at_ms)])
                        },
                    )
                    .print();
            }
        }
        Verb::Revoke { name } => {
            let revoked: ApiKey = ctx
                .calcifer()
                .await?
                .delete(&path(&["v1", "api-keys", name.trim()]))
                .await?;
            if ctx.json {
                output::json(&revoked);
            } else {
                println!(
                    "Revoked {}. The app that has it is refused from now on.",
                    revoked.name
                );
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

/// Its project as a person knows it: by name, or by id when it's gone from this computer.
fn project_of(key: &ApiKey) -> &str {
    key.project_name.as_deref().unwrap_or(&key.project)
}

fn day(ms: i64) -> String {
    jiff::Timestamp::from_millisecond(ms)
        .unwrap_or_default()
        .strftime("%Y-%m-%d")
        .to_string()
}
