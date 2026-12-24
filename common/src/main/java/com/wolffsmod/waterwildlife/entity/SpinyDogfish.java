package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spiny dogfish, Dornhai, aiguillat commun. A small shark that roams in packs, with a spine before each dorsal fin. */
public class SpinyDogfish extends WildFish
{
    public SpinyDogfish(EntityType<? extends SpinyDogfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPINY_DOGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spiny_dogfish.";
    }
}
