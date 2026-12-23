package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Oriental sweetlips, Orientalische Süßlippe, gaterin oriental. */
public class OrientalSweetlips extends WildFish
{
    public OrientalSweetlips(EntityType<? extends OrientalSweetlips> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ORIENTAL_SWEETLIPS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.oriental_sweetlips.";
    }
}
