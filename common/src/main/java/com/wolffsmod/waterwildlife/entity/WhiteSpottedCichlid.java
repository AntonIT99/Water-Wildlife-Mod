package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** White-spotted cichlid, Weißpunkt-Brabantbuntbarsch, tropheus à points blancs. Black with white spots when young. */
public class WhiteSpottedCichlid extends WildFish
{
    public WhiteSpottedCichlid(EntityType<? extends WhiteSpottedCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WHITE_SPOTTED_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.white_spotted_cichlid.";
    }
}
