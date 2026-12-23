package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red scorpionfish, Großer Roter Drachenkopf, chapon. Lies on the bottom and waits. */
public class RedScorpionfish extends WildFish
{
    public RedScorpionfish(EntityType<? extends RedScorpionfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_SCORPIONFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_scorpionfish.";
    }
}
