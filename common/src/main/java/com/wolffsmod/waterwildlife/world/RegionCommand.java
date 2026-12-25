package com.wolffsmod.waterwildlife.world;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.builder.ArgumentBuilder;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.brigadier.exceptions.Dynamic2CommandExceptionType;
import com.mojang.brigadier.exceptions.DynamicCommandExceptionType;
import com.mojang.brigadier.exceptions.SimpleCommandExceptionType;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Community;
import com.wolffsmod.waterwildlife.ecology.Realm;
import com.wolffsmod.waterwildlife.ecology.Realms;
import com.wolffsmod.waterwildlife.ecology.Waters;
import org.jetbrains.annotations.Nullable;

import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.arguments.coordinates.ColumnPosArgument;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.ComponentUtils;
import net.minecraft.server.level.ColumnPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ChunkPos;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * {@code /waterwildlife region} tells which part of the real world the waters here take their fish from, and
 * {@code region set} and {@code region reset} change that, for the whole area around or from one corner to another.
 */
public final class RegionCommand
{
    private static final String KEY = "commands.waterwildlife.region.";
    private static final String FROM = "from";
    private static final String TO = "to";
    /** A square of 80 kilometres, so that a mistyped number does not stop the server. */
    private static final int MOST_CELLS = 100_000;
    private static final SimpleCommandExceptionType TURNED_OFF = new SimpleCommandExceptionType(Component.translatable(KEY + "turned_off"));
    private static final SimpleCommandExceptionType NO_ANIMALS = new SimpleCommandExceptionType(Component.translatable(KEY + "no_animals"));
    private static final SimpleCommandExceptionType NO_WATER = new SimpleCommandExceptionType(Component.translatable(KEY + "no_water"));
    private static final Dynamic2CommandExceptionType TOO_LARGE = new Dynamic2CommandExceptionType((most, number) -> Component.translatable(KEY + "too_large", most, number));
    private static final DynamicCommandExceptionType AREA_TOO_LARGE = new DynamicCommandExceptionType(most -> Component.translatable(KEY + "area_too_large", most));

    private RegionCommand()
    {}

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher)
    {
        LiteralArgumentBuilder<CommandSourceStack> set = Commands.literal("set");
        for (Realm realm : Realm.values())
            set.then(change(Commands.literal(name(realm)), realm));
        dispatcher.register(Commands.literal(WaterWildlife.MOD_ID).requires(source -> source.hasPermission(Commands.LEVEL_GAMEMASTERS))
            .then(Commands.literal("region").executes(context -> tell(context.getSource())).then(set).then(change(Commands.literal("reset"), null))));
    }

    /** For all waters that fit, or only for those named. */
    private static LiteralArgumentBuilder<CommandSourceStack> change(LiteralArgumentBuilder<CommandSourceStack> command, @Nullable Realm realm)
    {
        List<Waters> fitting = Arrays.stream(Waters.values()).filter(waters -> realm == null || waters.canBelongTo(realm)).toList();
        where(command, fitting, realm);
        if (fitting.size() > 1)
            fitting.forEach(waters -> command.then(where(Commands.literal(name(waters)), List.of(waters), realm)));
        return command;
    }

    private static <T extends ArgumentBuilder<CommandSourceStack, T>> T where(T command, List<Waters> waters, @Nullable Realm realm)
    {
        return command.executes(context -> change(context.getSource(), areaAround(context.getSource()), waters, realm)).then(Commands.argument(FROM, ColumnPosArgument.columnPos())
            .then(Commands.argument(TO, ColumnPosArgument.columnPos()).executes(context -> change(context.getSource(), between(context), waters, realm))));
    }

    private static int tell(CommandSourceStack source) throws CommandSyntaxException
    {
        ServerLevel level = source.getLevel();
        BlockPos pos = BlockPos.containing(source.getPosition());
        requireRegions(level);
        Map<Waters, Set<Realm>> here = WildlifeSpawner.of(level).realmsAt(level, pos);
        if (here.isEmpty())
            throw NO_WATER.create();
        here.forEach((waters, realms) ->
        {
            boolean chosen = ChosenRealms.of(level).at(cell(pos.getX()), cell(pos.getZ()), waters) != null;
            source.sendSuccess(() -> Component.translatable(KEY + (chosen ? "here_chosen" : "here"), text(waters), text(realms)), false);
        });
        return here.size();
    }

    private static int change(CommandSourceStack source, Collection<Long> cells, List<Waters> waters, @Nullable Realm realm) throws CommandSyntaxException
    {
        ServerLevel level = source.getLevel();
        requireRegions(level);
        waters.forEach(one -> ChosenRealms.of(level).choose(cells, one, realm));
        WildlifeSpawner spawner = WildlifeSpawner.of(level);
        spawner.realmsChanged(level, cells);
        Component names = ComponentUtils.formatList(waters, Component.literal(", "), RegionCommand::text);
        source.sendSuccess(() -> realm == null ? Component.translatable(KEY + "reset", names, cells.size()) : Component.translatable(KEY + "set", names, text(realm), cells.size()), true);

        // Else it would look as if the command had done nothing.
        BlockPos pos = BlockPos.containing(source.getPosition());
        if (realm != null && cells.contains(ChunkPos.asLong(cell(pos.getX()), cell(pos.getZ()))))
            spawner.realmsAt(level, pos).forEach((one, realms) ->
            {
                if (waters.contains(one) && !realms.contains(realm))
                    source.sendSuccess(() -> Component.translatable(KEY + "nobody", text(realm), text(one), text(realms)), false);
            });
        return cells.size();
    }

    private static void requireRegions(ServerLevel level) throws CommandSyntaxException
    {
        if (!Dimensions.haveAnimals(level))
            throw NO_ANIMALS.create();
        if (WildlifeSpawner.realms(level).isMixed())
            throw TURNED_OFF.create();
    }

    // ---- places

    private static int cell(int block)
    {
        return Math.floorDiv(block, Community.CELL_SIZE);
    }

    private static Collection<Long> areaAround(CommandSourceStack source) throws CommandSyntaxException
    {
        requireRegions(source.getLevel());
        BlockPos pos = BlockPos.containing(source.getPosition());
        Set<Realms.Cell> cells = WildlifeSpawner.realms(source.getLevel()).cellsAround(cell(pos.getX()), cell(pos.getZ()), MOST_CELLS);
        if (cells.size() > MOST_CELLS)
            throw AREA_TOO_LARGE.create(MOST_CELLS);
        return cells.stream().map(cell -> ChunkPos.asLong(cell.x(), cell.z())).collect(Collectors.toSet());
    }

    /** Every cell that the rectangle touches. */
    private static Collection<Long> between(CommandContext<CommandSourceStack> context) throws CommandSyntaxException
    {
        ColumnPos from = ColumnPosArgument.getColumnPos(context, FROM);
        ColumnPos to = ColumnPosArgument.getColumnPos(context, TO);
        int minX = cell(Math.min(from.x(), to.x()));
        int maxX = cell(Math.max(from.x(), to.x()));
        int minZ = cell(Math.min(from.z(), to.z()));
        int maxZ = cell(Math.max(from.z(), to.z()));
        long number = (maxX - minX + 1L) * (maxZ - minZ + 1L);
        if (number > MOST_CELLS)
            throw TOO_LARGE.create(MOST_CELLS, number);
        Collection<Long> cells = new HashSet<>();
        for (int x = minX; x <= maxX; x++)
            for (int z = minZ; z <= maxZ; z++)
                cells.add(ChunkPos.asLong(x, z));
        return cells;
    }

    // ---- texts

    private static String name(Enum<?> value)
    {
        return value.name().toLowerCase(Locale.ROOT);
    }

    private static Component text(Waters waters)
    {
        return Component.translatable(KEY + "waters." + name(waters));
    }

    private static Component text(Realm realm)
    {
        return Component.translatable("guide.waterwildlife.realm." + name(realm));
    }

    private static Component text(Set<Realm> realms)
    {
        return ComponentUtils.formatList(new ArrayList<>(realms), Component.literal(", "), RegionCommand::text);
    }
}
