package com.wolffsmod.waterwildlife.world;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.brigadier.exceptions.DynamicCommandExceptionType;
import com.mojang.brigadier.exceptions.SimpleCommandExceptionType;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Occasion;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.ecology.WaterSurvey;
import com.wolffsmod.waterwildlife.registry.WildSpecies;

import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.ComponentUtils;
import net.minecraft.server.level.ServerLevel;

import java.util.List;

/** Lets operators see what happens in the waters around them, and start events of their own. */
public final class EventCommand
{
    private static final String KEY = "commands.waterwildlife.event.";
    /** In regions on each side. Beyond that no chunks are loaded as a rule. */
    private static final int AROUND = 3;
    private static final SimpleCommandExceptionType NO_ANIMALS = new SimpleCommandExceptionType(Component.translatable("commands.waterwildlife.region.no_animals"));
    private static final DynamicCommandExceptionType NOT_HERE = new DynamicCommandExceptionType(event -> Component.translatable(KEY + "not_here", event));

    private EventCommand()
    {}

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher)
    {
        LiteralArgumentBuilder<CommandSourceStack> start = Commands.literal("start");
        for (WaterEvent event : WaterEvent.values())
            start.then(Commands.literal(event.id()).executes(context -> start(context.getSource(), event)));
        dispatcher.register(Commands.literal(WaterWildlife.MOD_ID).requires(source -> source.hasPermission(Commands.LEVEL_GAMEMASTERS)).then(Commands.literal("event").then(start)
            .then(Commands.literal("list").executes(context -> list(context.getSource()))).then(Commands.literal("stop").executes(context -> stop(context.getSource())))));
    }

    private static int start(CommandSourceStack source, WaterEvent event) throws CommandSyntaxException
    {
        Occasion<WildSpecies> occasion = spawner(source).startEvent(source.getLevel(), BlockPos.containing(source.getPosition()), event);
        if (occasion == null)
            throw NOT_HERE.create(name(event));
        source.sendSuccess(() -> Component.translatable(KEY + "started", describe(occasion)), true);
        return 1;
    }

    private static int stop(CommandSourceStack source) throws CommandSyntaxException
    {
        int number = spawner(source).stopEvents();
        source.sendSuccess(() -> Component.translatable(KEY + "stopped", number), true);
        return number;
    }

    private static int list(CommandSourceStack source) throws CommandSyntaxException
    {
        List<Occasion<WildSpecies>> occasions = spawner(source).eventsAround(source.getLevel(), BlockPos.containing(source.getPosition()), AROUND);
        if (occasions.isEmpty())
            source.sendSuccess(() -> Component.translatable(KEY + "none", (2 * AROUND + 1) * WaterSurvey.REGION_SIZE), false);
        // A bloom or an eel night goes on in many squares at once.
        occasions.stream().map(EventCommand::describe).distinct().forEach(text -> source.sendSuccess(() -> text, false));
        return occasions.size();
    }

    private static WildlifeSpawner spawner(CommandSourceStack source) throws CommandSyntaxException
    {
        ServerLevel level = source.getLevel();
        if (!Dimensions.haveAnimals(level))
            throw NO_ANIMALS.create();
        return WildlifeSpawner.of(level);
    }

    private static Component describe(Occasion<WildSpecies> occasion)
    {
        Component animals = ComponentUtils.formatList(occasion.animals().keySet(), Component.literal(", "), species -> species.type().get().getDescription());
        Occasion.Place place = occasion.place();
        return place == null
            ? Component.translatable(KEY + "around", name(occasion.event()), animals)
            : Component.translatable(KEY + "at", name(occasion.event()), animals, place.x(), place.y(), place.z());
    }

    private static Component name(WaterEvent event)
    {
        return Component.translatable("event.waterwildlife." + event.id());
    }
}
