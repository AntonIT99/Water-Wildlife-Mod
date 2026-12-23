package com.wolffsmod.waterwildlife.guide;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.wolffsmod.waterwildlife.WaterWildlife;

import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.commands.arguments.EntityArgument;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerPlayer;

import java.util.Collection;
import java.util.List;

/** {@code /waterwildlife guide reveal on|off [players]} shows everything in the field guide, for as long as it is on. */
public final class GuideCommand
{
    private static final String PLAYERS = "players";

    private GuideCommand()
    {}

    public static void register(CommandDispatcher<CommandSourceStack> dispatcher)
    {
        dispatcher.register(Commands.literal(WaterWildlife.MOD_ID).requires(source -> source.hasPermission(Commands.LEVEL_GAMEMASTERS))
            .then(Commands.literal("guide").then(Commands.literal("reveal").then(turn("on", true)).then(turn("off", false)))));
    }

    private static LiteralArgumentBuilder<CommandSourceStack> turn(String word, boolean revealed)
    {
        return Commands.literal(word).executes(context -> reveal(context.getSource(), List.of(context.getSource().getPlayerOrException()), revealed))
            .then(Commands.argument(PLAYERS, EntityArgument.players()).executes(context -> reveal(context.getSource(), EntityArgument.getPlayers(context, PLAYERS), revealed)));
    }

    private static int reveal(CommandSourceStack source, Collection<ServerPlayer> players, boolean revealed)
    {
        String text = "commands.waterwildlife.guide." + (revealed ? "revealed" : "hidden");
        for (ServerPlayer player : players)
        {
            FieldGuide.reveal(player, revealed);
            source.sendSuccess(() -> Component.translatable(text, player.getDisplayName()), true);
        }
        return players.size();
    }
}
