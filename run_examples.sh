for file in examples/*.rs; do
 cargo run --example "$(basename "$file" .rs)"
done