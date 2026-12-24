package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic stargazer, Himmelsgucker, uranoscope. Lies buried with only eyes and mouth above the sand. */
public class AtlanticStargazer extends WildFish
{
    public AtlanticStargazer(EntityType<? extends AtlanticStargazer> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_STARGAZER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_stargazer.";
    }
}
