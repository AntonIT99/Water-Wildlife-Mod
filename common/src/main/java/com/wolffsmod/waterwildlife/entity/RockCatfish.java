package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rock catfish, Felsenwels, poisson-chat des rochers. Lies between the stones of South African rapids. */
public class RockCatfish extends WildFish
{
    public RockCatfish(EntityType<? extends RockCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROCK_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rock_catfish.";
    }
}
