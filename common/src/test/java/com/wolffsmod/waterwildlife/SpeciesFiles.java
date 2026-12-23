package com.wolffsmod.waterwildlife;

import java.io.IOException;
import java.net.URISyntaxException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.stream.Stream;

/** The species as the files name them, for tests that cannot start the registries. A list written out here would be one more to extend. */
public final class SpeciesFiles
{
    private static final String MODELS = "/assets/waterwildlife/models/item";
    private static final String ENDING = "_spawn_egg.json";

    private SpeciesFiles()
    {}

    /** By their spawn eggs, not by their models: so a missing model is found too. */
    public static List<String> names() throws IOException, URISyntaxException
    {
        Path folder = Path.of(Objects.requireNonNull(SpeciesFiles.class.getResource(MODELS), MODELS).toURI());
        try (Stream<Path> files = Files.list(folder))
        {
            return files.map(file -> file.getFileName().toString()).filter(name -> name.endsWith(ENDING)).map(name -> name.substring(0, name.length() - ENDING.length())).sorted().toList();
        }
    }
}
