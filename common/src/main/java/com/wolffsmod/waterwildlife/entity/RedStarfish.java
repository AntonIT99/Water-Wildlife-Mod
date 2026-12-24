package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red starfish, Purpurstern, étoile de mer rouge. Creeps over rocks on its tube feet, so slowly that one hardly sees it. */
public class RedStarfish extends WildWalker
{
    public RedStarfish(EntityType<? extends RedStarfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_STARFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_starfish.";
    }
}
