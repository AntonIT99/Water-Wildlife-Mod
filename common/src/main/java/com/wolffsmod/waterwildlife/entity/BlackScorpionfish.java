package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Black scorpionfish, Brauner Drachenkopf, rascasse brune. The small brown scorpionfish of shallow rocks. */
public class BlackScorpionfish extends WildFish
{
    public BlackScorpionfish(EntityType<? extends BlackScorpionfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLACK_SCORPIONFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.black_scorpionfish.";
    }
}
