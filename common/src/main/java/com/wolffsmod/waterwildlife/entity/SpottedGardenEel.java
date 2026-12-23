package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted garden eel, Ohrfleck-Röhrenaal, hétérocongre tacheté. Lives in colonies on the sand, each in its own burrow. */
public class SpottedGardenEel extends WildFish
{
    public SpottedGardenEel(EntityType<? extends SpottedGardenEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_GARDEN_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_garden_eel.";
    }
}
