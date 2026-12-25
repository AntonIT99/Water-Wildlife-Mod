package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.guide.Journal;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** What the field guide says about events: those the reader has witnessed by name, and when and where to look for the others. */
final class EventNotes
{
    private static final String KEY = "event.waterwildlife.";

    private EventNotes()
    {}

    static Component summary(Journal journal)
    {
        return Component.translatable("guide.waterwildlife.events", Arrays.stream(WaterEvent.values()).filter(event -> isSeen(journal, event)).count(), WaterEvent.values().length);
    }

    static List<Component> lines(Journal journal)
    {
        List<Component> lines = new ArrayList<>();
        for (WaterEvent event : WaterEvent.values())
        {
            String key = KEY + event.id();
            lines.add(isSeen(journal, event) ? Component.translatable(key) : Component.literal("?").withStyle(ChatFormatting.DARK_GRAY));
            lines.add(Component.literal("  ").append(Component.translatable(key + ".hint")).withStyle(ChatFormatting.GRAY));
        }
        return lines;
    }

    private static boolean isSeen(Journal journal, WaterEvent event)
    {
        return journal.entry(Journal.keyOf(event)) != null;
    }
}
