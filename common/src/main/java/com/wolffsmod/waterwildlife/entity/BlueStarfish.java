package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blue starfish, Blauer Seestern, étoile de mer bleue. Lies in plain sight on the reef flat. */
public class BlueStarfish extends WildWalker
{
    public BlueStarfish(EntityType<? extends BlueStarfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUE_STARFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blue_starfish.";
    }
}
