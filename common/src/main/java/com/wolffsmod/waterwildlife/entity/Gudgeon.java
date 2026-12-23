package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Gudgeon, Gründling, goujon. Searches sandy ground in small groups. */
public class Gudgeon extends WildFish
{
    public Gudgeon(EntityType<? extends Gudgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GUDGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.gudgeon.";
    }
}
