package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black rockcod, Schwarzer Antarktisdorsch, bocasse noire. Lies among the seaweed of Antarctic shores. */
public class BlackRockcod extends WildFish
{
    public BlackRockcod(EntityType<? extends BlackRockcod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_ROCKCOD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_rockcod.";
    }
}
