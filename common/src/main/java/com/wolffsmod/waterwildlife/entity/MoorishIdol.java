package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Moorish idol, Halfterfisch, idole maure. In pairs and threes, always on the move. */
public class MoorishIdol extends WildFish
{
    public MoorishIdol(EntityType<? extends MoorishIdol> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MOORISH_IDOL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.moorish_idol.";
    }
}
