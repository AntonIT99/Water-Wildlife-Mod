package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blind gudgeon, Blinde Höhlengrundel, dormeur aveugle. Hangs in the ground water of north-western Australia. */
public class BlindGudgeon extends WildFish
{
    public BlindGudgeon(EntityType<? extends BlindGudgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLIND_GUDGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blind_gudgeon.";
    }
}
