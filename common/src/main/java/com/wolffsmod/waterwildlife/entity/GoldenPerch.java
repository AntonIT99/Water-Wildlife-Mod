package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Golden perch, Australischer Goldbarsch, perche dorée. Wanders far through the rivers of the outback. */
public class GoldenPerch extends WildFish
{
    public GoldenPerch(EntityType<? extends GoldenPerch> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GOLDEN_PERCH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.golden_perch.";
    }
}
