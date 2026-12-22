package com.wolffsmod.waterwildlife;

import org.junit.jupiter.api.Test;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

/** Shared code must build on both loaders, so it may name neither. */
class LoaderBoundaryTest
{
    @Test
    void sharedCodeNamesNoLoader() throws IOException
    {
        try (Stream<Path> files = Files.walk(Path.of(System.getProperty("waterwildlife.commonSources"))))
        {
            List<Path> sources = files.filter(file -> file.toString().endsWith(".java")).toList();
            assertFalse(sources.isEmpty(), "no shared sources found");
            assertEquals(List.of(), sources.stream().filter(LoaderBoundaryTest::namesLoader).toList());
        }
    }

    private static boolean namesLoader(Path source)
    {
        try
        {
            String text = Files.readString(source);
            return text.contains("net.minecraftforge") || text.contains("net.neoforged");
        }
        catch (IOException e)
        {
            throw new UncheckedIOException(e);
        }
    }
}
