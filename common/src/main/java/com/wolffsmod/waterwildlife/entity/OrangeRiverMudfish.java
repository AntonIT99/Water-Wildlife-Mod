package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Orange River mudfish, Oranje-Fransenlipper, labéo de l'Orange. Grazes the rapids of the Orange River. */
public class OrangeRiverMudfish extends WildFish
{
    public OrangeRiverMudfish(EntityType<? extends OrangeRiverMudfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ORANGE_RIVER_MUDFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.orange_river_mudfish.";
    }
}
