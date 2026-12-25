package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Painted spiny lobster, Bunte Languste, langouste bariolée. Shows its white feelers from under a ledge. */
public class PaintedSpinyLobster extends WildFish
{
    public PaintedSpinyLobster(EntityType<? extends PaintedSpinyLobster> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PAINTED_SPINY_LOBSTER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.painted_spiny_lobster.";
    }
}
