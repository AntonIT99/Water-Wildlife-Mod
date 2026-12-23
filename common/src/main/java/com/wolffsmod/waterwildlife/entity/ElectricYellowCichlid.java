package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Electric yellow cichlid, Gelber Labidochromis, labido jaune. The yellow fish of Lake Malawi, well known from aquariums. */
public class ElectricYellowCichlid extends WildFish
{
    public ElectricYellowCichlid(EntityType<? extends ElectricYellowCichlid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ELECTRIC_YELLOW_CICHLID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.electric_yellow_cichlid.";
    }
}
